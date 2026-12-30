# Sculpts the rider and finishes the bike, then bakes soft shading into every vertex.
# usage: blender -b --factory-startup --python tools/sculpt.py -- tools/bike.json.gz <out dir>
import sys,json,math,numpy as np
import openvdb as vdb
from mathutils.bvhtree import BVHTree
from mathutils import Vector
SRC,OUT=sys.argv[sys.argv.index('--')+1:][:2]
raw=json.load(__import__('gzip').open(SRC));A=np.array
rng=np.random.default_rng(4)
# ---------- distance fields. p is (n,3): x across (mirrored), y up, z forward ----------
def ln(p):return np.sqrt((p*p).sum(-1))
def cone(p,a,b,r0,r1,sx=1.):
    a,b=A(a,float),A(b,float);s=A([1/sx,1,1.]);q=(p-a)*s;d=(b-a)*s;t=np.clip((q@d)/(d@d),0,1);return ln(q-t[:,None]*d)-(r0+(r1-r0)*t)
def ell(p,c,r):
    r=A(r,float);q=(p-A(c))/r;k=ln(q);return k*(k-1)/np.maximum(ln(q/r),1e-6)
def rbox(p,c,h,r,rx=0,ry=0,rz=0):
    q=p-A(c)
    for ang,(i,j) in((rx,(1,2)),(ry,(2,0)),(rz,(0,1))):
        if ang:
            c_,s_=math.cos(ang),math.sin(ang);a,b=q[:,i]*c_+q[:,j]*s_,-q[:,i]*s_+q[:,j]*c_;q=q.copy();q[:,i],q[:,j]=a,b
    d=np.abs(q)-(A(h)-r);return ln(np.maximum(d,0))+np.minimum(d.max(-1),0)-r
def su(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k;return np.minimum(a,b)-h*h*k*.25
def ss(a,b,k):return -su(-a,b,k)
def si(a,b,k):return -su(-a,-b,k)
def mir(f):return lambda p:f(np.concatenate([np.abs(p[:,:1]),p[:,1:]],1))
g3=rng.random((64,64,64))
def noise(p,f):
    q=p*f+31.7;i=np.floor(q).astype(int);t=q-i;t=t*t*(3-2*t);i&=63;j=(i+1)&63;o=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1):
                o=o+g3[(j if a else i)[:,0],(j if b else i)[:,1],(j if c else i)[:,2]]*(t[:,0] if a else 1-t[:,0])*(t[:,1] if b else 1-t[:,1])*(t[:,2] if c else 1-t[:,2])
    return o-.5
HIP,KNE,ANK,SHO,ELB,WRI=(.112,.975,-.41),(.222,.79,.085),(.182,.43,-.165),(.182,1.185,.115),(.322,.985,.14),(.318,.935,.335)
def along(p,a,b):
    a,b=A(a),A(b);d=b-a;return ((p-a)@d)/(d@d)
def bump(x,c,w):return np.exp(-((x-c)/w)**2)
def body0(p):
    t=cone(p,(0,1.012,-.415),(0,1.08,-.25),.100,.108,1.30)
    t=su(t,cone(p,(0,1.075,-.25),(0,1.165,-.03),.112,.128,1.34),.07)
    t=su(t,cone(p,(0,1.165,-.03),(0,1.205,.12),.124,.085,1.5),.07)
    t=su(t,cone(p,(0,1.2,.12),(0,1.275,.215),.075,.062),.05)
    t=su(t,cone(p,(.068,.985,-.425),(.100,.965,-.36),.084,.084),.10)
    leg=su(cone(p,HIP,KNE,.090,.062),cone(p,KNE,ANK,.062,.043),.035);leg=su(leg,cone(p,(.212,.72,-.03),(.198,.58,-.13),.045,.05),.05)
    arm=su(cone(p,SHO,ELB,.064,.048),cone(p,ELB,WRI,.05,.036),.03);arm=su(arm,cone(p,(.10,1.21,.07),SHO,.07,.066),.05)
    return su(su(t,leg,.045),arm,.045)
def folds(p):
    n=noise(p,16)*.7+noise(p,34)*.3;o=0
    for a,b,c,w,f,k,back in((SHO,ELB,.92,.22,46,.0042,A([-.5,.2,-.5])),(ELB,WRI,.10,.24,40,.0036,A([-.5,.2,.6])),(HIP,KNE,.93,.16,60,.0046,A([0,-1,-.3])),(KNE,ANK,.10,.18,56,.0046,A([0,.2,-1])),(HIP,KNE,.06,.2,48,.0055,A([.3,.6,.9])),(KNE,ANK,.62,.14,52,.003,A([0,0,-1]))):
        t=along(p,a,b);d=cone(p,a,b,0,0);o=o+k*np.sin(t*f+n*5.5)*bump(t,c,w)*np.clip(1.25-d/.12,0,1)
    tz=np.clip((p[:,2]+.42)/.5,0,1);side=np.clip(np.abs(p[:,0])/.13,0,1)
    o=o+.0042*np.sin(p[:,2]*95+p[:,1]*30+n*6)*bump(p[:,2],-.27,.11)*(.35+.65*side)*(p[:,1]>.9)
    return o+n*.0060+noise(p,70)*.0014
def body(p):
    d=body0(p);near=d<.05;o=np.zeros(len(p));o[near]=folds(p[near]);return d-o
# stitched panel lines
def grooves(p):
    g=np.minimum(np.abs(p[:,0]-.062-.02*np.sin(p[:,2]*7)),np.abs(p[:,2]+.30+.25*(np.abs(p[:,0])-.08)))
    g=np.where((p[:,1]>1.02)&(p[:,2]<.2),g,9);t=along(p,SHO,ELB);g=np.where(p[:,0]>.21,np.minimum(g,np.abs(t-.62)*.25),g);t=along(p,HIP,KNE);return np.where((p[:,1]<1.02)&(p[:,0]>.05),np.minimum(g,np.abs(t-.60)*.55),g)
def suit(p):
    d=body(p);n=np.abs(d)<.03
    if n.any():d=d.copy();d[n]+=.0028*np.exp(-(grooves(p[n])/.0042)**2)
    return d
def armour(p):
    b=body0(p);sh=lambda reg,th:si(b-th,reg,.012)
    d=sh(ell(p,(.205,1.225,.10),(.082,.07,.105)),.017)                       # shoulder cup
    d=np.minimum(d,sh(ell(p,(.352,.985,.115),(.06,.062,.085)),.014))          # elbow
    d=np.minimum(d,sh(ell(p,(.245,.80,.12),(.075,.085,.09)),.016))            # knee
    d=np.minimum(d,sh(ell(p,(.20,.60,-.055),(.05,.12,.06)),.012))             # shin
    d=np.minimum(d,sh(ell(p,(.165,.945,-.375),(.06,.055,.10)),.011))         # hip
    # back protector: overlapping plates up the spine
    for i in range(6):
        z=-.36+i*.082;y=1.115+i*.0265;w=.040+.012*math.sin(i*.6)
        d=np.minimum(d,rbox(p,(0,y+.040-(.012 if i==0 else 0)+.010*math.sin(i*.55),z),(w,.013,.047),.010,rx=.30-.02*i))
    return d
def hump(p):
    d=ell(p,(0,1.283,.035),(.070,.040,.150));return ss(d,ell(p,(0,1.348,.06),(.018,.03,.20)),.012)
def boot(p):
    s=cone(p,(.196,.60,-.075),(.184,.455,-.155),.057,.050);s=su(s,rbox(p,(.178,.402,-.105),(.041,.036,.135),.034,rx=-.05),.05);s=su(s,rbox(p,(.176,.392,.01),(.042,.028,.05),.026),.03)
    s=np.minimum(s,rbox(p,(.186,.50,-.085),(.055,.05,.016),.012,rx=-.5));cut=np.minimum(np.abs(p[:,1]-.372)*1.,9)
    for y in(.445,.505,.56):s=su(s,rbox(p,(.188,y,-.13+(y-.43)*.42),(.062,.010,.066),.007,rx=-.35),.006)
    return s+.003*np.exp(-(cut/.004)**2)
def sole(p):
    d=rbox(p,(.177,.357,-.105),(.041,.010,.142),.008,rx=-.03);d=np.minimum(d,rbox(p,(.178,.343,-.205),(.036,.014,.038),.006));return ss(d,-(np.abs(((p[:,2]*42)%1)-.5)/42-.006),.002)
GA,GB=A([.262,.906,.428]),A([.366,.884,.383])
def glove(p):
    ax=(GB-GA)/np.linalg.norm(GB-GA);up=A([0,1.,0]);up=up-ax*(up@ax);up/=np.linalg.norm(up);fw=np.cross(ax,up);fw*=np.sign(fw[2]);d=np.full(len(p),9.)
    for i in range(4):
        c=GA+ax*(.020+i*.0215);R=.031;prev=None
        for k in range(6):
            a=2.45-k*.72;q=c+fw*math.cos(a)*R+up*math.sin(a)*R;r=.0125-.0006*k-.0008*(i==3)
            if prev is not None:d=su(d,cone(p,prev,q,r+.0004,r),.005 if k>1 else .010)
            if k in(1,2):d=np.minimum(d,rbox(p,q+(fw*math.cos(a)+up*math.sin(a))*.006,(.0075,.006,.008),.004,rx=a-1.6))
            prev=q
    pc=GA+ax*.052;w=A(WRI);d=su(d,cone(p,pc+up*.012-fw*.030,w+(pc-w)*.25,.027,.033,1.15),.02);d=su(d,cone(p,GA+ax*.004-fw*.020-up*.004,GA+ax*.004+fw*.018-up*.026,.013,.011),.01)
    e=A(ELB);cu=cone(p,w+(e-w)*.02,w+(e-w)*.34,.041,.053);t=along(p,WRI,ELB);cu=np.maximum(cu,-(cu+.006))if 0 else cu
    return su(su(d,cu,.012),cone(p,w+(e-w)*.30,w+(e-w)*.34,.056,.056),.004)
# helmet
def hel0(p):
    d=ell(p,(0,1.352,.258),(.127,.137,.156));d=su(d,ell(p,(0,1.285,.335),(.092,.066,.108)),.05);return su(d,ell(p,(0,1.30,.21),(.108,.085,.11)),.04)
def port(p):
    q=p-A([0,1.366,.40]);y=q[:,1]+.25*np.abs(p[:,0])**1.6*3;return np.maximum(np.abs(y)-.043+.12*np.maximum(np.abs(p[:,0])-.05,0),-(p[:,2]-.275))
def helmet(p):
    d=hel0(p);d=ss(d,np.maximum(port(p),-(d+.014)),.006)
    sp=ell(p,(0,1.452,.135),(.066,.015,.075));d=su(d,sp,.022)
    for x,y,z,h in((.055,1.468,.31,(.010,.02,.022)),(.052,1.292,.462,(.014,.008,.03)),(.045,1.375,.10,(.020,.008,.03))):d=ss(d,rbox(p,(x,y,z),h,.004,rx=.3),.005)
    return d+.0022*np.exp(-((port(p)-.012)/.0025)**2)
def liner(p):return np.maximum(cone(p,(0,1.262,.21),(0,1.30,.26),.088,.094),hel0(p)-(-.006)*0-.001)
def visor(p):return np.maximum(np.maximum(hel0(p)+.0045,port(p)-.004),.27-p[:,2])
# ---------- mechanical parts ----------
def engine(p):
    d=rbox(p,(0,.36,-.02),(.115,.085,.17),.03);x=np.abs(p[:,0])
    d=su(d,np.maximum(np.hypot(p[:,1]-.37,p[:,2]+.12)-.085,x-.135)-.004,.012);d=su(d,np.maximum(np.hypot(p[:,1]-.345,p[:,2]-.05)-.068,x-.142)-.004,.012)
    for cy,cz,rx in((.52,.13,-.5),(.52,-.10,.35)):
        d=np.minimum(d,rbox(p,(0,cy,cz),(.075,.10,.062),.012,rx=rx))
        c,s=math.cos(rx),math.sin(rx);t=(p[:,1]-cy)*c+(p[:,2]-cz)*s;f=rbox(p,(0,cy,cz),(.098,.088,.082),.01,rx=rx);d=np.minimum(d,np.maximum(f,np.abs(((t/.017)%1)-.5)*.017-.0028))
    for a in range(8):
        y,z=.37+.072*math.sin(a*.785),-.12+.072*math.cos(a*.785);d=np.minimum(d,np.maximum(np.hypot(p[:,1]-y,p[:,2]-z)-.007,x-.147))
    return d
def pipes(p):
    P=[(.05,.50,.21),(.075,.40,.29),(.085,.27,.24),(.095,.225,.05),(.12,.235,-.20),(.155,.30,-.42)];d=np.full(len(p),9.)
    for a,b in zip(P,P[1:]):d=su(d,cone(p,a,b,.021,.021),.012)
    m=cone(p,(.155,.31,-.42),(.178,.47,-.80),.036,.050);m=np.maximum(m,-(cone(p,(.176,.46,-.78),(.182,.50,-.90),.036,.036)));return np.minimum(d,m)
def fork(p):
    d=cone(p,(.100,.87,.50),(.108,.60,.69),.024,.024);d=np.minimum(d,rbox(p,(.055,.80,.548),(.07,.012,.036),.008,rx=-.6));return np.minimum(d,rbox(p,(.055,.885,.488),(.07,.011,.034),.008,rx=-.6))
def forklow(p):
    d=cone(p,(.107,.62,.677),(.113,.36,.858),.0305,.029);d=su(d,rbox(p,(.113,.352,.862),(.016,.034,.034),.01),.02);return su(d,rbox(p,(.090,.445,.775),(.022,.045,.026),.01,rx=.6),.01)
def caliper(p):
    d=rbox(p,(.086,.452,.79),(.022,.048,.027),.008,rx=.75)
    for o in(-.022,.022):d=su(d,np.maximum(np.hypot(p[:,1]-.452-o*.75,p[:,2]-.79-o*-.65)-.015,np.abs(p[:,0]-.098)-.018),.004)
    return np.minimum(d,rbox(p,(.080,.39,-.69),(.018,.034,.024),.008,rx=-.6))
def swing(p):
    d=cone(p,(.095,.42,-.24),(.112,.352,-.79),.034,.026,.6);d=su(d,rbox(p,(.112,.35,-.80),(.012,.036,.055),.01),.01);d=np.minimum(d,rbox(p,(.04,.42,-.40),(.075,.020,.026),.012));return ss(d,cone(p,(.12,.405,-.38),(.127,.365,-.66),.012,.010),.006)
def frame(p):
    d=cone(p,(.055,.80,.45),(.115,.66,.12),.034,.038,.55);d=su(d,cone(p,(.115,.66,.12),(.105,.44,-.24),.038,.034,.55),.02);d=np.minimum(d,cone(p,(.06,.80,-.20),(.052,.875,-.62),.014,.012));d=np.minimum(d,cone(p,(.1,.56,-.20),(.055,.84,-.48),.013,.012))
    return d
def shock(p):
    q=p-A([0,.56,-.34]);d=cone(p,(0,.68,-.27),(0,.44,-.42),.018,.018);ax=A([0,.24,.15]);ax/=np.linalg.norm(ax);t=q@ax;r=ln(q-t[:,None]*ax);th=np.arctan2(q[:,0],q@np.cross(ax,A([1.,0,0])));co=np.hypot(r-.031,((t/.019-th/6.2832)%1-.5)*.019)-.0052;return np.minimum(d,np.maximum(co,np.abs(t)-.10))
def cockpit(p):
    d=rbox(p,(0,.915,.50),(.065,.042,.012),.008,rx=-.75);d=np.minimum(d,cone(p,(.10,.905,.49),(.262,.906,.428),.0125,.0125));d=np.minimum(d,cone(p,GA,GB,.0165,.0165));d=np.minimum(d,cone(p,GB,GB+(GB-GA)*.12,.021,.019))
    d=np.minimum(d,cone(p,(.25,.900,.475),(.37,.877,.445),.0055,.005));d=np.minimum(d,rbox(p,(.215,.93,.47),(.022,.017,.018),.008));d=np.minimum(d,rbox(p,(.235,.905,.45),(.018,.02,.016),.006));return d
def hoses(p):
    d=np.full(len(p),9.)
    for P in([(.20,.925,.48),(.17,.94,.60),(.13,.80,.66),(.115,.60,.74),(.092,.49,.80)],[(.23,.90,.46),(.14,.88,.58),(.06,.78,.50)],[(.09,.40,-.66),(.10,.45,-.50),(.08,.47,-.25)]):
        for a,b in zip(P,P[1:]):d=su(d,cone(p,a,b,.0052,.0052),.008)
    return d
def rad(p):
    d=rbox(p,(0,.47,.335),(.10,.10,.016),.005,rx=.18);return np.minimum(d,np.maximum(rbox(p,(0,.47,.347),(.093,.09,.012),.003,rx=.18),np.abs(((p[:,1]*105)%1)-.5)/105-.0016))
def tail(p):
    d=cone(p,(0,.80,-.80),(0,.66,-1.02),.014,.010,1.6);return np.minimum(d,rbox(p,(0,.625,-1.045),(.075,.048,.004),.003,rx=-.45))
def pegs(p):
    d=cone(p,(.10,.36,-.12),(.235,.347,-.12),.012,.012);d=np.minimum(d,rbox(p,(.12,.38,-.16),(.008,.075,.045),.006,rx=.35));return np.minimum(d,cone(p,(.145,.375,.02),(.19,.375,.02),.009,.009))
def screws(p):
    d=np.full(len(p),9.)
    for x,y,z in((.236,.63,.58),(.227,.52,.34),(.234,.66,.40),(.215,.47,.16),(.195,.42,.02)):d=np.minimum(d,np.maximum(np.hypot(p[:,1]-y,p[:,2]-z)-.0085,np.abs(p[:,0]-x)-.004)-.0012)
    return d
# ---------- field -> mesh ----------
def mesh(f,lo,hi,h,mirror=True):
    if mirror:f=mir(f)
    lo,hi=A(lo),A(hi);n=np.ceil((hi-lo)/h).astype(int)+1;X=np.stack(np.meshgrid(*[lo[i]+np.arange(n[i])*h for i in range(3)],indexing='ij'),-1).reshape(-1,3)
    v=np.concatenate([f(c) for c in np.array_split(X,max(1,len(X)//400000))]).reshape(n).astype(np.float32);g=vdb.FloatGrid(1.);g.copyFromArray(np.clip(v,-1,1))
    P,Q=g.convertToQuads(0.);P=P.astype(float)*h+lo;grad=lambda q,e:np.stack([f(q+e*k)-f(q-e*k) for k in np.eye(3)],1)
    for _ in range(3):
        G=grad(P,h*.25);G/=np.maximum(np.linalg.norm(G,axis=1),1e-9)[:,None];P-=G*np.clip(f(P),-h*.6,h*.6)[:,None]
    N=grad(P,.0011);N/=np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]
    T=np.concatenate([Q[:,[0,1,2]],Q[:,[0,2,3]]]);fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    if (fn*N[T[:,0]]).sum()<0:T=T[:,[0,2,1]];fn=-fn
    return P,N,T[np.linalg.norm(fn,axis=1)>1e-12]
def soup(name,ang=.55):  # weld a triangle list, keep hard edges
    P=A(raw[name]).reshape(-1,3);T=np.arange(len(P)).reshape(-1,3);fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);ok=np.linalg.norm(fn,axis=1)>1e-10;T,fn=T[ok],fn[ok];u,iv=np.unique(np.round(P,4),axis=0,return_inverse=True);iv=iv.ravel();T=iv[T];un=fn/np.linalg.norm(fn,axis=1)[:,None]
    at=[[] for _ in u]
    for i,t in enumerate(T):
        for v in t:at[v].append(i)
    keys={};op=[];on=[];ot=[]
    for i,t in enumerate(T):
        r=[]
        for v in t:
            fs=A(at[v]);m=fs[(un[fs]@un[i])>math.cos(ang)];n=fn[m].sum(0);n/=np.linalg.norm(n)+1e-12;k=(v,*np.round(n,2))
            if k not in keys:keys[k]=len(op);op.append(u[v]);on.append(n)
            r.append(keys[k])
        ot.append(r)
    return A(op),A(on),A(ot)
def flip(m):return m[0],-m[1],m[2][:,[0,2,1]]
def tyre(n=200,m=26,w=.072,tread=True):
    P=[];
    def pt(a,b,off):
        c=-1.28+2.56*b;s=np.sin(c);k=np.sign(s)*np.abs(s)**.92;R=.243+w*np.cos(c)*1.02+off;return np.stack([.066*k*(1+off*3),R*np.cos(a),R*np.sin(a)],-1)
    a,b=np.meshgrid(np.arange(n)/n*2*np.pi,np.arange(m+1)/m,indexing='ij')
    def off(a,b):
        x=(b-.5)*2;ph=(a/(2*np.pi)*26+np.abs(x)*1.15)%1;g=np.exp(-((ph-.5)/.055)**2)*np.clip((np.abs(x)-.10)/.06,0,1)*np.clip((.74-np.abs(x))/.08,0,1);g2=np.exp(-((np.abs(x)-.86)/.018)**2)*.35;return -.0042*np.clip(g+g2,0,1)if tread else 0*a
    P=pt(a,b,off(a,b));e=1e-3;da=pt(a+e,b,off(a+e,b))-pt(a-e,b,off(a-e,b));db=pt(a,b+e,off(a,b+e))-pt(a,b-e,off(a,b-e));N=np.cross(da,db);N/=np.linalg.norm(N,axis=-1)[...,None]+1e-12
    if (N[0,m//2]@P[0,m//2])<0:N=-N
    i=np.arange(n)[:,None]*(m+1)+np.arange(m)[None];j=((np.arange(n)+1)%n)[:,None]*(m+1)+np.arange(m)[None];T=np.concatenate([np.stack([i,j,i+1],-1).reshape(-1,3),np.stack([i+1,j,j+1],-1).reshape(-1,3)]);P=P.reshape(-1,3);N=N.reshape(-1,3);f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    if (f*N[T[:,0]]).sum()<0:T=T[:,[0,2,1]]
    return P,N,T
def disc(p):
    x=np.abs(p[:,0]);r=np.hypot(p[:,1],p[:,2]);a=np.arctan2(p[:,1],p[:,2]);d=np.maximum(np.abs(x-.064)-.0024,np.abs(r-.135)-.024)
    for k,(rr,n) in enumerate(((.124,24),(.136,24),(.148,24))):
        q=((a/(2*np.pi)*n+k/3)%1-.5)*2*np.pi/n*rr;d=np.maximum(d,-(np.hypot(q,r-rr)-.0040))
    s=np.maximum(np.maximum(np.abs(x-.064)-.003,np.abs(((a/(2*np.pi)*6)%1-.5)*2*np.pi/6*r)-.008),np.abs(r-.085)-.035);return np.minimum(d,s)
def sprocket(p):
    r=np.hypot(p[:,1],p[:,2]);a=np.arctan2(p[:,1],p[:,2]);d=np.maximum(np.abs(p[:,0]+.082)-.004,np.abs(r-.075-.0035*np.sign(np.sin(a*38))*np.clip(np.abs(np.sin(a*38))*3,0,1))-.018);return d
parts={}
def add(name,m,mask=None):
    P,N,T=m;k=np.zeros(len(P)) if mask is None else mask(P);parts[name]=[P,N,T,np.clip(k,0,1)]
def join(*ms):
    P,N,T=[],[],[];o=0
    for m in ms:P.append(m[0]);N.append(m[1]);T.append(m[2]+o);o+=len(m[0])
    return np.concatenate(P),np.concatenate(N),np.concatenate(T)
# colour panels: .5 is the edge of the painted area
def side(p,a,b,t0,t1,w):  # stripe down the outside of a limb
    a,b=A(a),A(b);d=b-a;t=np.clip(((p-a)@d)/(d@d),0,1);q=p-a-t[:,None]*d;q=q/(ln(q)[:,None]+1e-6);d=d/np.linalg.norm(d);o=A([1.,0,0])-d*d[0];o/=np.linalg.norm(o);T=((p-a)@(b-a))/((b-a)@(b-a));return np.minimum((q@o-w)*.045,np.minimum(T-t0,t1-T)*.3)
def suitmask(p):
    p=np.concatenate([np.abs(p[:,:1]),p[:,1:]],1);q=p[:,0];t=along(p,SHO,ELB);sl=np.minimum(np.minimum((t-.0),.56-t)*.25,.085-cone(p,SHO,ELB,0,0))
    yoke=np.minimum(np.minimum(p[:,2]+.03+(q-.1)*.9,(q-.066)),.23-q)
    leg=np.minimum(side(p,HIP,KNE,.22,.80,.90),.13-cone(p,HIP,KNE,0,0));sh=np.minimum(side(p,KNE,ANK,.25,.72,.55),.09-cone(p,KNE,ANK,0,0));d=np.maximum(np.maximum(sl,yoke),leg);return .5+d/.03
def helmask(p):
    p=np.concatenate([np.abs(p[:,:1]),p[:,1:]],1);return .5+np.minimum(.017-np.abs(p[:,0]-.046-.12*np.clip(p[:,2]-.2,0,1)),p[:,1]-1.335)/.02
def _old(p):
    q=np.abs(p[:,0]);a=.022-np.abs(q-.050-.10*np.clip(p[:,2]-.2,0,1));b=.018-np.abs(p[:,1]-1.300-.2*(p[:,2]-.1));return .5+np.maximum(np.where(p[:,1]>1.37,a,-1),np.where(p[:,2]<.30,b,-1))/.02
def fairmask(p):
    q=np.abs(p[:,0]);a=np.minimum(.020-np.abs(p[:,1]-.615-.42*(p[:,2]-.45)),q-.13);b=np.minimum(.013-np.abs(q-.045),p[:,1]-.70);return .5+np.maximum(a,b)/.02
def _old2(p):
    q=np.abs(p[:,0]);a=.035-np.abs(p[:,1]-.60-.42*(p[:,2]-.45));a=np.where(q>.12,a,-1);b=np.where(p[:,2]<-.5,.016-np.abs(p[:,0])*.0-np.abs(p[:,1]-.98+.62*(p[:,2]+.8)),-1);c=np.where((p[:,2]>.5)&(q<.05),.022-q,-1);return .5+np.maximum(np.maximum(a,b),c)/.02
for L,(hs,hh,hm) in enumerate(((.0092,.0072,.0070),(.0205,.0165,.0175))):
    s='' if L==0 else '_l'
    add('suit'+s,mesh(suit,(-.43,.46,-.64),(.43,1.36,.42),hs),suitmask)
    add('armour'+s,join(mesh(armour,(-.44,.44,-.5),(.44,1.36,.26),hs*.85),mesh(hump,(-.1,1.2,-.16),(.1,1.37,.24),hs*.85)))
    add('boots'+s,join(mesh(boot,(-.27,.33,-.28),(.27,.66,.09),hs*.9),mesh(glove,(-.42,.82,.17),(.42,1.02,.5),hs*(.52 if L==0 else .8))))
    add('sole'+s,join(mesh(sole,(-.25,.31,-.27),(.25,.39,.06),hs*.8),mesh(liner,(-.12,1.15,.09),(.12,1.36,.37),hs*1.2)))
    add('helmet'+s,mesh(helmet,(-.15,1.18,.0),(.15,1.53,.52),hh),helmask)
    add('visor'+s,mesh(visor,(-.15,1.27,.24),(.15,1.43,.46),hh*.8))
    add('metal'+s,join(mesh(engine,(-.17,.24,-.24),(.17,.68,.25),hm*(1. if L==0 else 1.3)),mesh(forklow,(-.16,.30,.62),(.16,.68,.92),hm*1.15),mesh(swing,(-.16,.29,-.88),(.16,.48,-.2),hm*1.2)))
    add('steel'+s,join(mesh(pipes,(-.25,.18,-.92),(.25,.55,.33),hm*1.1),mesh(fork,(-.14,.56,.42),(.14,.93,.74),hm*1.1)))
    add('dark'+s,join(*([mesh(frame,(-.17,.40,-.66),(.17,.88,.52),hm*1.3),mesh(cockpit,(-.42,.83,.36),(.42,.99,.55),hm),mesh(tail,(-.1,.55,-1.10),(.1,.84,-.76),hm*1.1),mesh(rad,(-.12,.35,.29),(.12,.6,.39),hm*.95)]+([mesh(hoses,(-.27,.36,-.70),(.27,.97,.84),.0052),mesh(pegs,(-.26,.28,-.23),(.26,.48,.05),hm)]if L==0 else []))))
    if L==0:add('gold',join(mesh(caliper,(-.14,.33,-.74),(.14,.53,.85),.0062),mesh(shock,(-.05,.40,-.46),(.05,.70,-.22),.0045)))
    add('disc'+s,join(mesh(disc,(-.07,-.17,-.17),(.07,.17,.17),.0042 if L==0 else .0095),mesh(sprocket,(-.09,-.1,-.1),(-.07,.1,.1),.0045 if L==0 else .009,False)))
    add('tyre'+s,tyre()if L==0 else tyre(56,12,tread=False))
for n in('paint','accent','glass','rim'):add(n,soup(n)if n=='rim'else flip(soup(n)),fairmask if n=='paint' else None)
# glowing seams: smooth curves laid on the new suit, then thickened
f=mir(lambda q:np.minimum(np.minimum(suit(q),armour(q)),hump(q)));S=[]
def tube(C,r,k=7):
    t=np.gradient(C,axis=0);t/=ln(t)[:,None];u=np.cross(t,A([.3,1,.2]));u/=ln(u)[:,None];v=np.cross(t,u);a=np.arange(k)/k*2*np.pi;N=u[:,None]*np.cos(a)[None,:,None]+v[:,None]*np.sin(a)[None,:,None];P=C[:,None]+N*r;n=len(C);i=np.arange(n-1)[:,None]*k+np.arange(k)[None];j=np.arange(n-1)[:,None]*k+(np.arange(k)+1)%k
    T=np.concatenate([np.stack([i,j,i+k],-1).reshape(-1,3),np.stack([j,j+k,i+k],-1).reshape(-1,3)]);P=P.reshape(-1,3);N=N.reshape(-1,3);w=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    return P,N,T if (w*N[T[:,0]]).sum()>0 else T[:,[0,2,1]]
for sx in(-1,1):
    for K in([(.125,1.215,.15),(.105,1.24,-.03),(.082,1.19,-.24),(.060,1.10,-.42),(.052,1.04,-.53)],[(.238,1.13,.115),(.300,1.03,.13),(.350,.965,.17),(.352,.935,.27)],[(.17,.98,-.42),(.225,.93,-.22),(.262,.86,-.03)]):
        K=A(K)*[sx,1,1];u=np.linspace(0,len(K)-1,44);C=np.stack([np.interp(u,np.arange(len(K)),K[:,q]) for q in range(3)],1)
        for it in range(14):
            G=np.stack([f(C+.006*k)-f(C-.006*k) for k in np.eye(3)],1);G/=ln(G)[:,None]+1e-9;C=C-G*np.clip(f(C)-.001,-.03,.03)[:,None]
            if it<11:C[1:-1]=C[1:-1]*.4+(C[:-2]+C[2:])*.3
        S.append(tube(C,.0042))
add('seamR',join(*S))
# ---------- soft shading ----------
W=('tyre','disc','rim');dirs=rng.normal(size=(44,3));dirs/=np.linalg.norm(dirs,axis=1)[:,None]
def bake(names,occ,far):
    PP,TT,o=[],[],0
    for n in occ:PP.append(parts[n][0]);TT.append(parts[n][2]+o);o+=len(parts[n][0])
    b=BVHTree.FromPolygons(np.concatenate(PP).tolist(),np.concatenate(TT).tolist())
    for n in names:
        P,N=parts[n][:2];ao=np.zeros(len(P))
        for i,(p,nn) in enumerate(zip(P,N)):
            D=dirs+nn*1.02;D/=np.linalg.norm(D,axis=1)[:,None];o=Vector(p+nn*.003);s=0.
            for d in D[:28]:
                h=b.ray_cast(o,Vector(d),far)
                s+=1. if h[0] is None else (h[3]/far)**.8*.75
            ao[i]=s/28
        parts[n].append(ao)
allb=[n for n in parts if not n.endswith('_l') and n not in W and n!='seamR'];low=[n for n in parts if n.endswith('_l') and n[:-2] not in W]
bake(allb,allb,.30);bake(low,low+['paint','accent'],.30);bake([n for n in parts if n.replace('_l','') in W],['tyre','rim'],.12);parts['seamR'].append(np.ones(len(parts['seamR'][0])))
# ---------- write ----------
buf=bytearray();head={}
def put(a):
    while len(buf)%4:buf.append(0)
    o=len(buf);buf.extend(a.tobytes());return o
for n,(P,N,T,K,ao) in parts.items():
    c=np.stack([np.clip(ao,0,1)*255,K*255],1).round().astype(np.uint8);head[n]=dict(v=len(P),i=T.size,p=put((np.clip(P,-1.63,1.63)*20000).round().astype(np.int16)),n=put((np.nan_to_num(N)*32767).round().astype(np.int16)),c=put(c),x=put(T.astype(np.uint16 if len(P)<65536 else np.uint32).ravel()),w=len(P)>=65536)
    print(f'{n:10} verts {len(P):6} tris {len(T):6} shade {ao.mean():.2f}')
import gzip;open(OUT+'/bike.bin.gz','wb').write(gzip.compress(bytes(buf),9));json.dump(head,open(OUT+'/bike_head.json','w'),separators=(',',':'));print('bytes',len(buf),'tris near',sum(len(v[2]) for k,v in parts.items() if not k.endswith('_l')),'far',sum(len(v[2]) for k,v in parts.items() if k.endswith('_l') or k in('paint','accent','glass','rim')))
