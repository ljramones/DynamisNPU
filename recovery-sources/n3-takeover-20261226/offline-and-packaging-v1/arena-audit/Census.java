package org.dynamisengine.npu;
import java.util.*;
class Census {
    public static void main(String[] args) {
        int start=CountingArena.opened;
        System.out.println("cycle,arenas_opened,arenas_closed,live_handles,leases");
        for(int i=0;i<50;i++) {
            try(var m=TestHooks.model(0,1); var s=m.openSession("main")) {
                var t=Tensor.ofFloat32(new long[]{1},new float[]{i});
                if(!t.equals(s.predict(Map.of("x",t)).outputs().get("y"))) throw new AssertionError();
                var withState=new FunctionSignature("main",s.signature().inputs(),s.signature().outputs(),
                    List.of(new TensorSpec("state",ScalarType.FLOAT32,List.of(1L))));
                TestHooks.guardOf(s).call(handle -> {
                    var labeled=new NpuSession(m,withState,handle);
                    if(labeled.predict(Map.of("x",t)).status()!=NpuException.Code.UNSUPPORTED) throw new AssertionError();
                    return null;
                });
            }
            var c=TestHooks.census();
            if(c[0]!=0||c[1]!=0||CountingArena.opened!=CountingArena.closed) throw new AssertionError();
            System.out.printf("%d,%d,%d,%d,%d%n",i+1,CountingArena.opened-start,CountingArena.closed,c[0],c[1]);
        }
    }
}
