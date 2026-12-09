// Persistent CSR GPU matrix-vector products; shared memory vectors on Apple Silicon.
import Foundation
import Metal
import Darwin
func fail(_ s:String)->Never {FileHandle.standardError.write(Data((s+"\n").utf8));exit(1)}
func load(_ p:String)->Data {do{return try Data(contentsOf:URL(fileURLWithPath:p))}catch{fail("Read failed: \(p)")}}
guard let device=MTLCreateSystemDefaultDevice(),let queue=device.makeCommandQueue() else {fail("Metal GPU unavailable; no fallback")}
let source="""
#include <metal_stdlib>
using namespace metal;
kernel void csr_mv(device const uint* row [[buffer(0)]],device const uint* col [[buffer(1)]],
 device const float* a [[buffer(2)]],device const float* x [[buffer(3)]],device float* y [[buffer(4)]],
 constant uint& n [[buffer(5)]],uint i [[thread_position_in_grid]]) {
 if(i>=n)return;
 float s=0.0f;
 for(uint j=row[i];j<row[i+1];++j)s=fma(a[j],x[col[j]],s);
 y[i]=s;
}
kernel void csr_mv_half(device const uint* row [[buffer(0)]],device const uint* col [[buffer(1)]],
 device const half* a [[buffer(2)]],device const float* x [[buffer(3)]],device float* y [[buffer(4)]],
 constant uint& n [[buffer(5)]],uint i [[thread_position_in_grid]]) {
 if(i>=n)return;
 float s=0.0f;
 for(uint j=row[i];j<row[i+1];++j)s=fma(float(a[j]),x[col[j]],s);
 y[i]=s;
}
"""
let options=MTLCompileOptions();options.mathMode = .safe
let library:MTLLibrary
let pipeline32:MTLComputePipelineState
let pipeline16:MTLComputePipelineState
do {
 library=try device.makeLibrary(source:source,options:options)
 pipeline32=try device.makeComputePipelineState(function:library.makeFunction(name:"csr_mv")!)
 pipeline16=try device.makeComputePipelineState(function:library.makeFunction(name:"csr_mv_half")!)
}catch{fail("Metal kernel compilation failed: \(error)")}
var half=false
var row:MTLBuffer?;var col:MTLBuffer?;var vals:MTLBuffer?;var xb:MTLBuffer?;var yb:MTLBuffer?
var maps=[(UnsafeMutableRawPointer,Int)]();var n=0
func mapVector(_ path:String,_ count:Int)->MTLBuffer {
 let fd=open(path,O_RDWR);if fd<0 {fail("Cannot open vector map")}
 let size=((count*4+4095)/4096)*4096
 let ptr=mmap(nil,size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0)!;close(fd)
 if ptr==MAP_FAILED {fail("mmap failed")}
 maps.append((ptr,size))
 guard let b=device.makeBuffer(bytesNoCopy:ptr,length:size,options:.storageModeShared,deallocator:nil) else {fail("Metal shared vector map failed")}
 return b
}
func buffer(_ data:Data)->MTLBuffer {return data.withUnsafeBytes { device.makeBuffer(bytes:$0.baseAddress!,length:data.count,options:.storageModeShared)! }}
func reply(_ object:[String:Any]) {
 let data=try! JSONSerialization.data(withJSONObject:object,options:.sortedKeys)
 FileHandle.standardOutput.write(data);FileHandle.standardOutput.write(Data([10]))
}
reply(["ready":true,"device":device.name,"unified_memory":device.hasUnifiedMemory])
while let line=readLine() {
 do {
  let cmd=try JSONSerialization.jsonObject(with:Data(line.utf8)) as! [String:Any]
  let op=cmd["op"] as! String
  if op=="close" {reply(["closed":true]);break}
  if op=="load" {
   row=nil;col=nil;vals=nil;xb=nil;yb=nil
   for (ptr,size) in maps {munmap(ptr,size)};maps=[]
   let dir=cmd["dir"] as! String;n=cmd["n"] as! Int
   half=(cmd["precision"] as? String)=="float16"
   row=buffer(load(dir+"/row.i32"));col=buffer(load(dir+"/col.i32"));vals=buffer(load(dir+(half ? "/values.f16" : "/values.f32")))
   xb=mapVector(dir+"/x.f32",n);yb=mapVector(dir+"/y.f32",n)
   reply(["loaded":true,"n":n]);continue
  }
  if op=="update" {
   let data=load(cmd["path"] as! String)
   if data.count != vals!.length {fail("CSR value length changed")}
   _=data.withUnsafeBytes { memcpy(vals!.contents(),$0.baseAddress!,data.count) }
   reply(["updated":true]);continue
  }
  if op=="matvec" {
   let cb=queue.makeCommandBuffer()!;cb.label="Sparse CFD CSR matvec"
   let pipeline=half ? pipeline16 : pipeline32
   let encoder=cb.makeComputeCommandEncoder()!;encoder.setComputePipelineState(pipeline)
   for (i,b) in [row,col,vals,xb,yb].enumerated() {encoder.setBuffer(b,offset:0,index:i)}
   var count=UInt32(n);encoder.setBytes(&count,length:4,index:5)
   let width=min(128,pipeline.maxTotalThreadsPerThreadgroup)
   encoder.dispatchThreads(MTLSize(width:n,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
   encoder.endEncoding();cb.commit();cb.waitUntilCompleted()
   if cb.status != .completed {fail("GPU execution failed: \(String(describing:cb.error))")}
   reply(["gpu_seconds":cb.gpuEndTime-cb.gpuStartTime]);continue
  }
  fail("Unknown operation")
 }catch{fail("Invalid command: \(error)")}
}
