// MPS GPU LU with float64 CPU residuals and iterative refinement.
import Foundation
import Metal
import MetalPerformanceShaders
import Accelerate

func fail(_ message:String)->Never {
    FileHandle.standardError.write(Data((message+"\n").utf8));exit(1)
}
let start=ProcessInfo.processInfo.systemUptime
let dir=URL(fileURLWithPath:CommandLine.arguments[1])
let settings=try JSONSerialization.jsonObject(with:Data(contentsOf:dir.appendingPathComponent("input.json"))) as! [String:Any]
let n=settings["n"] as! Int
let repeats=settings["repeats"] as! Int
if n>7000 { fail("Dense Metal proof-of-concept limited to 7000 unknowns") }
guard let device=MTLCreateSystemDefaultDevice(),let queue=device.makeCommandQueue() else { fail("No Metal GPU available; CPU fallback is disabled") }
let ad=try Data(contentsOf:dir.appendingPathComponent("matrix.f64"))
let bd=try Data(contentsOf:dir.appendingPathComponent("rhs.f64"))
let a=ad.withUnsafeBytes { Array($0.bindMemory(to:Double.self)) }
let b=bd.withUnsafeBytes { Array($0.bindMemory(to:Double.self)) }
if a.count != n*n || b.count != n { fail("Invalid matrix input size") }
let stride=MPSMatrixDescriptor.rowBytes(fromColumns:n,dataType:.float32)
let vd=MPSMatrixDescriptor.rowBytes(fromColumns:1,dataType:.float32)
let ab=device.makeBuffer(length:n*stride,options:.storageModeShared)!
let luBuffer=device.makeBuffer(length:n*stride,options:.storageModeShared)!
let rhsBuffer=device.makeBuffer(length:n*vd,options:.storageModeShared)!
let xBuffer=device.makeBuffer(length:n*vd,options:.storageModeShared)!
let pivotStride=MPSMatrixDescriptor.rowBytes(fromColumns:n,dataType:.uInt32)
let pivotBuffer=device.makeBuffer(length:pivotStride,options:.storageModeShared)!
let info=device.makeBuffer(length:4,options:.storageModeShared)!
let af=ab.contents().bindMemory(to:Float.self,capacity:n*stride/4)
for i in 0..<n { for j in 0..<n { af[i*(stride/4)+j]=Float(a[i*n+j]) } }
let desc=MPSMatrixDescriptor(rows:n,columns:n,rowBytes:stride,dataType:.float32)
let vdesc=MPSMatrixDescriptor(rows:n,columns:1,rowBytes:vd,dataType:.float32)
let am=MPSMatrix(buffer:ab,descriptor:desc)
let lm=MPSMatrix(buffer:luBuffer,descriptor:desc)
let bm=MPSMatrix(buffer:rhsBuffer,descriptor:vdesc)
let xm=MPSMatrix(buffer:xBuffer,descriptor:vdesc)
let pm=MPSMatrix(buffer:pivotBuffer,descriptor:MPSMatrixDescriptor(rows:1,columns:n,rowBytes:pivotStride,dataType:.uInt32))
let lu=MPSMatrixDecompositionLU(device:device,rows:n,columns:n)
let solve=MPSMatrixSolveLU(device:device,transpose:false,order:n,numberOfRightHandSides:1)
func complete(_ cb:MTLCommandBuffer) {
    cb.commit();cb.waitUntilCompleted()
    if cb.status != .completed { fail("Metal command failed: \(String(describing:cb.error))") }
}
let bn=sqrt(b.reduce(0){$0+$1*$1})
var records=[[String:Any]]()
var answer=[Double](repeating:0,count:n)
for rep in 0...repeats {
    let t0=ProcessInfo.processInfo.systemUptime
    let factor=queue.makeCommandBuffer()!;factor.label="CFD thermal LU factorization"
    lu.encode(commandBuffer:factor,sourceMatrix:am,resultMatrix:lm,pivotIndices:pm,info:info)
    complete(factor)
    if info.contents().load(as:Int32.self) != 0 { fail("GPU LU factorization reported failure") }
    var x=[Double](repeating:0,count:n)
    var residual=b
    var residualNorm=1.0
    var refinements=0
    var gpuTime=factor.gpuEndTime-factor.gpuStartTime
    while residualNorm>1e-10 && refinements<8 {
        let bf=rhsBuffer.contents().bindMemory(to:Float.self,capacity:n*vd/4)
        for i in 0..<n { bf[i*(vd/4)]=Float(residual[i]) }
        let cb=queue.makeCommandBuffer()!;cb.label="CFD thermal GPU correction solve"
        solve.encode(commandBuffer:cb,sourceMatrix:lm,rightHandSideMatrix:bm,pivotIndices:pm,solutionMatrix:xm)
        complete(cb);gpuTime+=cb.gpuEndTime-cb.gpuStartTime
        let xf=xBuffer.contents().bindMemory(to:Float.self,capacity:n*vd/4)
        for i in 0..<n { x[i]+=Double(xf[i*(vd/4)]) }
        residual=b
        cblas_dgemv(CblasRowMajor,CblasNoTrans,Int32(n),Int32(n),-1,a,Int32(n),x,1,1,&residual,1)
        residualNorm=sqrt(residual.reduce(0){$0+$1*$1})/max(bn,1e-30)
        refinements+=1
    }
    if !residualNorm.isFinite || residualNorm>1e-10 { fail("GPU iterative refinement did not converge: \(residualNorm)") }
    if rep>0 { records.append(["solve_with_refinement_seconds":ProcessInfo.processInfo.systemUptime-t0,"gpu_command_seconds":gpuTime,"correction_solves":refinements,"relative_scaled_residual":residualNorm]) }
    answer=x
}
try answer.withUnsafeBytes { try Data($0).write(to:dir.appendingPathComponent("solution.f64")) }
let result:[String:Any]=["device":device.name,"unified_memory":device.hasUnifiedMemory,"backend":"Apple Metal Performance Shaders LU","GPU_factor_and_triangular_solves":true,"CPU_float64_residual_and_accumulation":true,"n":n,"warmup_runs":1,"timings":records,"process_internal_seconds":ProcessInfo.processInfo.systemUptime-start,"dense_memory_bytes":n*stride*2+a.count*8]
let output=try JSONSerialization.data(withJSONObject:result,options:[.prettyPrinted,.sortedKeys])
try output.write(to:dir.appendingPathComponent("metal_metrics.json"))
print(String(data:output,encoding:.utf8)!)
