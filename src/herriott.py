"""Off-axis Herriott ray tracing and aperture diagnostics."""
import numpy as np
from .optics import propagation, mirror

def trace(r_cc:float,r_cx:float,length:float,round_trips:int,x0:float,y0:float,theta_x:float,theta_y:float) -> dict:
    """Trace independent paraxial x/y rays and record mirror hits."""
    p=propagation(length); mcc=mirror(r_cc); mcx=mirror(r_cx)
    rx=np.array([x0,theta_x],float); ry=np.array([y0,theta_y],float)
    cc=[(rx[0],ry[0])]; cx=[]
    for _ in range(round_trips):
        rx=p@rx; ry=p@ry; cx.append((rx[0],ry[0])); rx=mcx@rx; ry=mcx@ry
        rx=p@rx; ry=p@ry; cc.append((rx[0],ry[0])); rx=mcc@rx; ry=mcc@ry
    return {"cc":np.asarray(cc),"cx":np.asarray(cx)}

def diagnostics(hits:dict, aperture_diameter:float, footprint_radius:float=0) -> dict:
    """Check clipping and minimum same-mirror spot separation."""
    arrays=[a for a in (hits["cc"],hits["cx"]) if len(a)]
    clipping=any(np.any(np.linalg.norm(a,axis=1)+footprint_radius > aperture_diameter/2) for a in arrays)
    distances=[]
    for a in arrays:
        if len(a)>1:
            d=np.linalg.norm(a[:,None,:]-a[None,:,:],axis=2); distances.extend(d[np.triu_indices(len(a),1)])
    return {"clipping":bool(clipping),"min_separation":float(min(distances)) if distances else float("inf")}
