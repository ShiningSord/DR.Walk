import com.comsol.model.*;
import com.comsol.model.util.ModelUtil;

/** All solves use the same SI-scaled Cartesian problem. The perturbation model
 * has no adjoint physics, objective derivative or stored adjoint solution. */
public class ComsolBlind {
    static final String R="0.44*(1+0.16*cos(4*s-0.5)+0.11*sin(3*s+0.3))";
    static final String F="(2+1.5*cos(pi*x)*sin(pi*y))";
    static final String G="(4*(x^2-y^2)/(x^2+y^2))";
    static final String E="(u+4*x*y/(x^2+y^2))";
    static final String[] PHI={"1","x","y"};
    static String velocity(int d){
        if(d<0)return "0";
        if(d==0)return "0.4";
        if(d<=8)return "0.4*"+((d%2==1)?"cos":"sin")+"("+((d+1)/2)+"*s)";
        int[] centers={1,4,7,10};
        return "0.4*((1+cos(s-2*pi*"+centers[d-9]+"/12))/2)^8";
    }
    static void geometry(Model m,int d,double t){
        GeomSequence g=m.component("comp1").geom("geom1");
        String r="("+R+"+("+t+")*("+velocity(d)+"))";
        g.feature("hole").set("coord",new String[]{r+"*cos(s)",r+"*sin(s)"});
        g.run();
    }
    static void addPDE(Model m,boolean adj){
        String tag=adj?"adj":"c";
        m.component("comp1").physics().create(tag,"CoefficientFormPDE","geom1");
        if(adj)m.component("comp1").physics(tag).field("dimensionless").field("w");
        if(adj)m.component("comp1").physics(tag).field("dimensionless").component(new String[]{"w"});
        m.component("comp1").physics(tag).prop("ShapeProperty").set("order",4);
        m.component("comp1").physics(tag).feature("cfeq1").set("c","1");
        m.component("comp1").physics(tag).feature("cfeq1").set("a","4");
        m.component("comp1").physics(tag).feature("cfeq1").set("f",adj?"0":F);
        for(String b:new String[]{"inner","outer"}){
            boolean inner=b.equals("inner");
            m.component("comp1").physics(tag).create(b,"FluxBoundary",1);
            m.component("comp1").physics(tag).feature(b).selection().named(b);
            m.component("comp1").physics(tag).feature(b).set("q",inner?"1.5":"2");
            m.component("comp1").physics(tag).feature(b).set("g",inner?"0":(adj?E:G));
        }
    }
    static Model createModel(double h,boolean adj){
        Model m=ModelUtil.create("Exp1");
        m.component().create("comp1",true);
        m.component("comp1").sorder("quartic");
        GeomSequence g=m.component("comp1").geom().create("geom1",2);
        g.create("disk","Circle");
        g.feature("disk").set("r",1.);
        g.create("hole","ParametricCurve");
        g.feature("hole").set("parmax","2*pi");
        g.feature("hole").set("rtol",1e-10);
        g.feature("hole").set("maxknots",8192);
        g.create("solid","ConvertToSolid");
        g.feature("solid").selection("input").set(new String[]{"hole"});
        g.create("diff","Difference");
        g.feature("diff").selection("input").set(new String[]{"disk"});
        g.feature("diff").selection("input2").set(new String[]{"solid"});
        geometry(m,-1,0);
        m.component("comp1").selection().create("inner","Box");
        m.component("comp1").selection("inner").set("entitydim",1);
        m.component("comp1").selection("inner").set("condition","inside");
        for(String a:new String[]{"x","y"}){
            m.component("comp1").selection("inner").set(a+"min",-.65);
            m.component("comp1").selection("inner").set(a+"max",.65);
        }
        m.component("comp1").selection().create("outer","Complement");
        m.component("comp1").selection("outer").set("entitydim",1);
        m.component("comp1").selection("outer").set("input",new String[]{"inner"});
        addPDE(m,false);
        if(adj)addPDE(m,true);
        MeshSequence mesh=m.component("comp1").mesh().create("mesh1");
        mesh.create("tri","FreeTri");
        mesh.feature("size").set("custom","on");
        mesh.feature("size").set("hmax",h);
        mesh.feature("size").set("hmin",h/20);
        mesh.feature("size").set("hcurve",0.065);
        mesh.feature("size").set("hgrad",1.25);
        m.study().create("std1");
        m.study("std1").create("stat","Stationary");
        return m;
    }
    static void integral(Model m,String name,String boundary,String... expr){
        m.result().numerical().create(name,boundary==null?"IntSurface":"IntLine");
        if(boundary==null)m.result().numerical(name).selection().all();
        else m.result().numerical(name).selection().named(boundary);
        m.result().numerical(name).set("expr",expr);
        m.result().numerical(name).set("intorderactive","on");
        m.result().numerical(name).set("intorder",12);
    }
    static void solve(Model m,double h,boolean adj,int d,double t){
        long tic=System.nanoTime();
        if(d>=0 && d<13)geometry(m,d,t);
        String f=d>=13?F+"+("+t+")*("+PHI[d-13]+")":F;
        m.component("comp1").physics("c").feature("cfeq1").set("f",f);
        MeshSequence mesh=m.component("comp1").mesh("mesh1");
        mesh.run();
        m.study("std1").run();
        if(d==-1){
            integral(m,"out","outer","0.5*"+E+"^2","1","2*u-"+G,"u*(2*u-"+G+")");
            integral(m,"in","inner","1","1.5*u","1.5*u^2");
            integral(m,"bulk",null,"1","4*u-"+F,"ux^2+uy^2+4*u^2-u*"+F);
            if(adj){
                integral(m,"ao","outer","2*w-"+E,"w*(2*w-"+E+")");
                integral(m,"ai","inner","1.5*w","1.5*w^2");
                integral(m,"ab",null,"4*w","wx^2+wy^2+4*w^2","w","w*x","w*y","w*w");
            }
        }
        if(d>=0)m.result().numerical("bulk").set("expr",new String[]{"1","4*u-("+f+")","ux^2+uy^2+4*u^2-u*("+f+")"});
        double[][] o=m.result().numerical("out").getReal();
        double[][] i=m.result().numerical("in").getReal();
        double[][] b=m.result().numerical("bulk").getReal();
        System.out.println("EXP1,"+h+","+adj+","+d+","+t+","+mesh.getNumElem("tri")+","+m.sol("sol1").getSize()[0]+","+o[0][0]+","+o[1][0]+","+i[0][0]+","+b[0][0]+","+(b[1][0]+o[2][0]+i[1][0])+","+(b[2][0]+o[3][0]+i[2][0])+","+((System.nanoTime()-tic)/1e9));
        if(adj){
            o=m.result().numerical("ao").getReal();
            i=m.result().numerical("ai").getReal();
            b=m.result().numerical("ab").getReal();
            System.out.println("ADJ,"+h+","+(o[0][0]+i[0][0]+b[0][0])+","+(o[1][0]+i[1][0]+b[1][0])+","+b[2][0]+","+b[3][0]+","+b[4][0]+","+b[5][0]);
        }
    }
    static void sample(Model m,double h){
        int n=2048,N=129;
        double[][] xy=new double[2][2*n+N*N];
        for(int j=0;j<2*n;j++){
            double t=2*Math.PI*(j%n)/n;
            double r=j<n?.44*(1+.16*Math.cos(4*t-.5)+.11*Math.sin(3*t+.3)):1.;
            xy[0][j]=r*Math.cos(t);xy[1][j]=r*Math.sin(t);
        }
        for(int j=0;j<N*N;j++){
            xy[0][j+2*n]=((j%N)-64)/64.;xy[1][j+2*n]=(j/N-64)/64.;
        }
        m.result().numerical().create("sample","Interp");
        m.result().numerical("sample").set("coord",xy);
        m.result().numerical("sample").set("expr",new String[]{"u","w","ux","uy","wx","wy"});
        double[][][] data=m.result().numerical("sample").getData();
        System.out.println("DIM,"+data.length+","+data[0].length+","+data[0][0].length);
        for(int j=0;j<xy[0].length;j++){
            StringBuilder row=new StringBuilder("FIELD,").append(h).append(",").append(j);
            for(int k=0;k<6;k++)row.append(",").append(data[k][0][j]);
            System.out.println(row.toString());
        }
        m.result().numerical().remove("sample");
    }
    public static void main(String[] args){
        System.out.println("VERSION,"+ModelUtil.getComsolVersion());
        for(double h:new double[]{.05,.025}){
            Model m=createModel(h,true);
            solve(m,h,true,-1,0);
            sample(m,h);
            ModelUtil.remove("Exp1");
        }
        Model m=createModel(.025,false);
        solve(m,.025,false,-1,0);
        for(int d=13;d<16;d++)for(double v:new double[]{.001,-.001})solve(m,.025,false,d,v);
        for(int d=0;d<13;d++)for(double v:new double[]{.002,-.002,.001,-.001})solve(m,.025,false,d,v);
        ModelUtil.remove("Exp1");
        System.out.println("EXP1_COMPLETE");
    }
}
