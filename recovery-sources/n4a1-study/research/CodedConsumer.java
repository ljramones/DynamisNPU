import java.nio.file.*;
import java.security.MessageDigest;
import java.time.Instant;
import java.util.*;
import java.util.concurrent.locks.LockSupport;
import org.dynamisengine.npu.*;

public final class CodedConsumer {
    private static native void pulse(int sample);
    static long epoch() {
        var t=Instant.now();
        return Math.addExact(Math.multiplyExact(t.getEpochSecond(),1_000_000_000L),t.getNano());
    }
    static void line(Path p,String row) throws Exception {
        Files.writeString(p,row+"\n",StandardOpenOption.CREATE,StandardOpenOption.APPEND);
    }
    static void mark(Path out,int sample) throws Exception {
        long before=System.nanoTime(); pulse(sample);long after=System.nanoTime();
        line(out.resolve("pulse.csv"),sample+","+before+","+after);
    }
    static void phase(Path out,String name) throws Exception {
        long a=System.nanoTime();Instant wall=Instant.now();long b=System.nanoTime();
        line(out.resolve("markers.csv"),name+","+a+","+wall+","+b);
    }
    static void until(long target) {
        long remaining;
        while ((remaining=target-epoch())>0) LockSupport.parkNanos(Math.min(remaining,5_000_000));
    }
    static void call(NpuSession s,Map<String,Tensor> req,int index,int slot,Path out) throws Exception {
        var pred=s.predict(req);
        Files.writeString(out.resolve("call-"+index+".json"),pred.receiptJson(),StandardOpenOption.CREATE_NEW);
        if(pred.status()!=NpuException.Code.OK)throw new IllegalStateException("retired prediction "+pred.status());
        var y=pred.outputs().get("y");
        if(y.type()!=ScalarType.FLOAT16 || !y.shapeList().equals(List.of(1L,128L,512L)))throw new IllegalStateException("descriptor");
        byte[] bytes=y.bytes();
        String digest=HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        Path file=out.resolve(digest+".bin");
        if(!Files.exists(file))Files.write(file,bytes,StandardOpenOption.CREATE_NEW);
        line(out.resolve("calls.csv"),index+","+slot+","+pred.receiptSha256()+","+digest);
    }
    public static void main(String[] args) throws Exception {
        Path f=Path.of(args[0]),out=Files.createDirectory(Path.of(args[2]));
        System.load(Path.of(args[3]).toAbsolutePath().toString());
        boolean sham=args[1].equals("sham");
        var starts=Files.readAllLines(Path.of(args[4]));
        phase(out,"entry");line(out.resolve("process"),""+ProcessHandle.current().pid());
        var req=sham ? Map.<String,Tensor>of() : Map.of("x",Tensor.of(ScalarType.FLOAT16,new long[]{1,128,512},Files.readAllBytes(f.resolve("x.f16"))));
        ModelArtifact art=sham ? null : ModelArtifact.inspect(f.resolve("r2b6-ffn-swiglu-fp16.aimodel"));
        if(!sham)for(var policy:List.of(ComputePolicy.EXCLUDE_GPU,ComputePolicy.REQUIRE_NEURAL_ENGINE)){
            try(var unused=art.prepare(policy)){throw new IllegalStateException("hard restriction admitted");}
            catch(NpuException e){if(e.code()!=NpuException.Code.POLICY_REFUSED)throw e;
                line(out.resolve("admission.csv"),policy.id()+",prepare,POLICY_REFUSED,0");}
        }
        phase(out,"prepare");
        try(var model=sham?null:art.prepare(ComputePolicy.fromId(args[1]));var session=sham?null:model.openSession("main")){
            phase(out,"ready"); int call=0;
            mark(out,0);
            long first=Long.parseLong(starts.get(0).split(",")[0]);until(first-1_500_000_000L);
            if(!sham)call(session,req,call++,-1,out);
            mark(out,1);
            for(int j=0;j<starts.size();j++){
                var fields=starts.get(j).split(",");long t=Long.parseLong(fields[0]);int count=Integer.parseInt(fields[1]);
                until(t);long actual=epoch();mark(out,2+j*2);
                if(!sham)for(int i=0;i<count;i++)call(session,req,call++,j,out);
                mark(out,3+j*2);
                line(out.resolve("delivery.csv"),j+","+t+","+actual+","+epoch()+","+(sham?0:count));
            }
            Thread.sleep(2100);mark(out,34);
            if(!sham)call(session,req,call++,-2,out);
            mark(out,35);phase(out,"teardown");
        }
        phase(out,"closed");
    }
}
