"""Plotly and static export plotting helpers."""
import io
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt

def spot_figure(points,aperture,w,show_footprint,title):
    """Return interactive front-view mirror spot plot."""
    fig=go.Figure(); a=np.linspace(0,2*np.pi,300)
    fig.add_trace(go.Scatter(x=aperture/2*np.cos(a)*1e3,y=aperture/2*np.sin(a)*1e3,mode="lines",name="镜面边界"))
    fig.add_trace(go.Scatter(x=points[:,0]*1e3,y=points[:,1]*1e3,mode="lines+markers+text",text=[str(i+1) for i in range(len(points))],textposition="top center",name="光斑序列"))
    if show_footprint:
        for x,y in points: fig.add_shape(type="circle",x0=(x-w)*1e3,x1=(x+w)*1e3,y0=(y-w)*1e3,y1=(y+w)*1e3,line_color="#38bdf8",opacity=.35)
    fig.update_layout(title=title,xaxis_title="x / mm",yaxis_title="y / mm",yaxis_scaleanchor="x",height=480)
    return fig

def beam_png(z,w,cx_position,waist_position):
    """Export a static beam-envelope PNG."""
    fig,ax=plt.subplots(figsize=(8,4)); ax.plot(z,w*1e3); ax.axvline(cx_position,color="r",ls="--",label="CX")
    ax.axvline(waist_position,color="k",ls=":",label="理论 waist"); ax.set(xlabel="z / m",ylabel="w / mm"); ax.legend(); fig.tight_layout()
    buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=180); plt.close(fig); return buf.getvalue()
