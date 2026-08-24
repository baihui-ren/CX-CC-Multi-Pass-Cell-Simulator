"""Streamlit UI for CX/CC multi-pass cell design."""
import io
import os
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.getcwd(), ".matplotlib-cache"))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from src.constants import LaserConfig,CellConfig,GasConfig
from src.optics import stability
from src.gaussian_beam import mode_summary
from src.nonlinear import nonlinear_summary,peak_power
from src.spectrum import gaussian_spectrum,spm_gaussian,bandwidth,transform_limit
from src.scan import geometry_scan,filter_and_rank
from src.plotting import beam_png
from src.utils import spectrum_from_upload
from src.input_telescope import reducer_summary,reducer_scan,gaussian_mode_overlap,peak_intensity

st.set_page_config(page_title="CX/CC Multi-Pass Cell Simulator",page_icon="🔬",layout="wide")
st.markdown("""<style>.block-container{padding-top:1.3rem}.metric-card{background:#0f172a;border:1px solid #334155;border-radius:12px;padding:12px}.small{color:#94a3b8;font-size:.85rem}</style>""",unsafe_allow_html=True)
st.title("CX/CC Multi-Pass Cell Simulator")
st.caption("Multi-Pass Cell — Herriott Beam Propagation and Nonlinear Broadening · 几何设计与第一轮实验估算")
with st.expander("📘 第一次使用？用 1 分钟看懂这个工具", expanded=True):
 st.markdown("""
**建议按这三个步骤使用：**

1. **先不改参数**：看「系统概览」里的稳定性、光束直径、B/pass 和风险提示。
2. **先做进腔缩束**：在「进腔前缩束」中调节平凸透镜焦距 `f_L` 和间距 `d`，让入腔光束同时匹配直径与波前曲率。
3. **再优化腔体**：查看腔内光束和非线性展宽；最后在「腔体参数扫描」中筛选 R_CC、R_CX 与 L。

左侧参数改动后会自动重算。**CC 是凹面镜（R>0），CX 是凸面镜（R<0）；RT 是完整往返次数。**
""")

laser0,cell0,gas0=LaserConfig(),CellConfig(),GasConfig()
with st.sidebar:
 st.header("输入参数")
 if st.button("加载当前实验候选参数",use_container_width=True): st.session_state.clear(); st.rerun()
 st.caption("这是当前模拟候选工作点，不是已被实验验证的最终参数。")
 st.subheader("激光 Laser")
 wavelength=st.number_input("中心波长 λ₀ / nm",100.,3000.,laser0.wavelength*1e9)/1e9
 spec_center=st.number_input("光谱中心 / nm",100.,3000.,laser0.spectrum_center*1e9)/1e9
 energy=st.number_input("缩束前单脉冲能量 / mJ",.001,100.,laser0.energy*1e3)/1e3
 tau=st.number_input("脉宽 τ_FWHM / fs",1.,10000.,laser0.pulse_fwhm*1e15)/1e15
 spec_fwhm=st.number_input("输入光谱 FWHM / nm",.01,500.,laser0.spectrum_fwhm*1e9)
 m2=st.number_input("M²",1.,10.,laser0.m2)
 uploaded=st.file_uploader("上传光谱 CSV / TXT",type=["csv","txt"],help="列名：wavelength_nm,intensity；上传后自动归一化")
 st.subheader("进腔前缩束 Input reducer")
 st.caption("按实际光路：平凸透镜 → 间距 d → 凸面镜 → 入腔面")
 d_input=st.number_input("初始光束直径 D / mm（1/e²）",.1,100.,15.)/1e3
 f_lens=st.number_input("平凸透镜焦距 f_L / mm",10.,5000.,500.)/1e3
 f_reducer_mirror=st.number_input("凸面镜等效焦距 f_M / mm（负值）",-5000.,-5.,-100.)/1e3
 reducer_d=st.number_input("透镜到凸面镜距离 d / mm",1.,5000.,400.)/1e3
 mirror_to_cell=st.number_input("凸面镜到入腔面距离 s / mm",0.,5000.,200.)/1e3
 reducer_aperture=st.number_input("缩束凸面镜有效口径 / mm",1.,200.,25.4)/1e3
 throughput=st.slider("缩束段总能量透过率",0.01,1.0,.95,.01,help="包含透镜透射、凸面镜反射及其它已知损耗")
 st.subheader("气体 Gas")
 n2=st.number_input("非线性折射率 n₂ / m²·W⁻¹",value=gas0.n2,format="%.3e")
 pressure=st.number_input("压力 / atm",.01,100.,gas0.pressure_atm)
 st.caption("默认值仅用于模型初始估算，实际设计应使用相应波长、气压和实验条件下的可靠 n₂ 数据。")
 st.subheader("腔体 Cell")
 rcc=st.number_input("CC 曲率半径 ROC / m（凹面为正）",.05,100.,cell0.r_cc)
 rcx=st.number_input("CX 曲率半径 ROC / m（凸面为负）",-100.,-.05,cell0.r_cx)
 length=st.number_input("镜间距 L / m",.01,20.,cell0.length)
 rt=st.number_input("往返次数 Round trip, RT",1,100,cell0.round_trips)
 aperture=st.number_input("镜面直径 / mm",1.,500.,cell0.aperture_diameter*1e3)/1e3
 lidt=st.number_input("镜面 LIDT / J·cm⁻²（0=未提供）",0.,100.,0.)

try:
 st_info=stability(rcc,rcx,length)
 mode=mode_summary(rcc,rcx,length,wavelength,m2)
 nl=nonlinear_summary(mode,wavelength,energy*throughput,tau,n2,gas0.n0,rt)
 telescope=reducer_summary(d_input,wavelength,m2,f_lens,f_reducer_mirror,reducer_d,mirror_to_cell)
except Exception as exc:
 st.error(f"当前参数无法完成模拟：{exc}"); st.stop()

tabs=st.tabs(["系统概览","进腔前缩束","腔内 Gaussian","非线性展宽","腔体参数扫描","实验参数表","模型说明"])
with tabs[0]:
 color={"稳定":"green","接近边界":"orange","不稳定":"red"}[st_info["status"]]
 st.markdown(f"### 线性稳定性：:<span style='color:{color}'>{st_info['status']}</span>",unsafe_allow_html=True)
 cols=st.columns(5)
 cols[0].metric("入腔 Peak power",f"{nl['peak_power']/1e9:.2f} GW")
 cols[1].metric("D_CC",f"{2e3*mode['w_cc']:.3f} mm"); cols[2].metric("D_CX",f"{2e3*mode['w_cx']:.3f} mm")
 cols[3].metric("B / pass",f"{nl['b_pass']/np.pi:.3f} π"); cols[4].metric("B total",f"{nl['b_total']/np.pi:.3f} π")
 c1,c2,c3=st.columns(3)
 c1.metric("|Tr(MRT)/2|",f"{abs(st_info['trace_half']):.4f}"); c2.metric("P / Pcr",f"{nl['p_ratio']:.2f}")
 c3.metric("zSF / L","∞" if not np.isfinite(nl['z_sf']) else f"{nl['z_sf']/length:.2f}")
 if mode["internal_waist"]: st.error(f"CC 与 CX 两镜之间存在真实 Gaussian waist（z={mode['z_waist']:.4f} m）。")
 else: st.success("光束在到达理论真实 waist 前已被 CX 镜重新改变波前，两镜间无真实 waist。")
 if max(2*mode["w_cc"],2*mode["w_cx"])>aperture: st.error("Gaussian 光束直径超过镜面有效口径，会发生 clipping。")
 else: st.success("CC/CX 镜面有效口径大于当前 Gaussian 光束直径。")
 st.info("LIDT 强烈依赖脉宽、波长、镀膜和测试标准。"+(f" 当前峰值 fluence/LIDT = {max(nl['fluence_cc'],nl['fluence_cx'])/1e4/lidt:.3f}" if lidt else " 未输入 LIDT。"))
with tabs[1]:
 st.markdown("### 平凸透镜–凸面镜缩束与入腔模式匹配")
 st.info("重要物理结论：理想线性光学元件不会改变脉冲峰值功率。缩束改变的是光斑面积和峰值强度；下方峰值功率仅按你设置的总透过率扣除损耗。")
 edit_col,result_col=st.columns(2)
 edit_col.success("可修改的实验输入：左侧的 D、f_L、f_M、d、s、透过率和口径。")
 result_col.info("自动计算的结果：各位置 D、入腔峰值功率、峰值强度和模式重叠，不能单独改数值。")
 st.markdown("**光路（展开坐标）：** `15 mm 输入光束 → 平凸透镜 f_L → 传播 d → 凸面镜 f_M<0 → 传播 s → CC 入腔面`")
 st.caption("当前按凸面镜反射后被折转/取出并直接传播到 CC 入腔面计算，即不会第二次穿过同一片平凸透镜。若你的实际光路是原路返回并再次穿过透镜，需要切换为双程透镜模型。")
 p_before=peak_power(energy,tau); p_after=nl["peak_power"]
 overlap=gaussian_mode_overlap(telescope["q_cell"],mode["q_cc"])
 cols=st.columns(3)
 cols[0].metric("初始光束直径 D",f"{d_input*1e3:.2f} mm")
 cols[1].metric("凸面镜处直径 D",f"{telescope['d_mirror']*1e3:.3f} mm")
 cols[2].metric("入腔面直径 D",f"{telescope['d_cell']*1e3:.3f} mm")
 cols2=st.columns(3)
 cols2[0].metric("目标腔体本征模 D_CC",f"{2*mode['w_cc']*1e3:.3f} mm")
 cols2[1].metric("入腔峰值功率",f"{p_after/1e9:.2f} GW",delta=f"{(throughput-1)*100:.1f}% 光学损耗")
 cols2[2].metric("直径+波前理想重叠",f"{100*overlap:.1f}%")
 z1=telescope["z_forward"]*1e3
 z2=(reducer_d+telescope["z_output"])*1e3
 reducer_fig=go.Figure()
 reducer_fig.add_trace(go.Scatter(x=z1,y=2*telescope["w_forward"]*1e3,mode="lines",line=dict(width=4,color="#2563eb"),name="透镜→凸面镜"))
 reducer_fig.add_trace(go.Scatter(x=z2,y=2*telescope["w_output"]*1e3,mode="lines",line=dict(width=4,color="#7c3aed"),name="凸面镜→入腔面（展开）"))
 reducer_fig.add_vline(x=0,line_dash="dash",annotation_text="平凸透镜")
 reducer_fig.add_vline(x=reducer_d*1e3,line_dash="dash",line_color="#dc2626",annotation_text="凸面镜")
 reducer_fig.add_vline(x=(reducer_d+mirror_to_cell)*1e3,line_dash="dash",line_color="#16a34a",annotation_text="CC 入腔面")
 reducer_fig.update_layout(title="缩束段光斑直径",xaxis_title="展开光程 / mm",yaxis_title="1/e² 光束直径 D / mm",height=470,hovermode="x unified",margin=dict(l=30,r=20,t=55,b=30))
 st.plotly_chart(reducer_fig,width="stretch",key="input_reducer_curve")
 c1,c2,c3,c4=st.columns(4)
 c1.metric("缩束倍率 D_in/D_cell",f"{d_input/telescope['d_cell']:.2f}×")
 c2.metric("最小光斑直径",f"{telescope['d_min']*1e3:.3f} mm")
 c3.metric("入腔峰值强度",f"{peak_intensity(p_after,telescope['d_cell'])/1e16:.3f} TW/cm²")
 c4.metric("入腔波前 ROC","∞" if not np.isfinite(telescope["roc_cell"]) else f"{telescope['roc_cell']:.3f} m")
 if telescope["d_mirror"] > reducer_aperture:
  st.error("凸面镜处光斑直径已超过设定有效口径，当前组合会发生 clipping。")
 elif telescope["d_mirror"] > .7*reducer_aperture:
  st.warning("凸面镜处光斑已占有效口径 70% 以上，实验中需要给指向漂移和 M² 留裕量。")
 else: st.success("凸面镜口径裕量正常。")
 if telescope["d_min"] < .3e-3: st.error("缩束段出现小于 0.30 mm 的光斑，空气非线性、光学表面损伤和对准敏感性风险较高。")
 if overlap<.5: st.warning("当前入腔光束与腔体 Gaussian 本征模匹配较差。不要只匹配直径，还需要同时匹配波前曲率。")
 elif overlap<.8: st.warning("模式匹配可用但仍有优化空间；优先扫描 f_L 和 d。")
 else: st.success("直径与波前曲率的理想同轴模式匹配较好。")
 st.caption("模式重叠是假设无像差、无偏心、无倾斜的理想 Gaussian 估计；实验中还需考虑 M²、镜片厚度、色差和装调误差。")
 st.markdown("### f 与 d 扫描：寻找可实验的工作点")
 st.caption("不再连续生成几千种焦距；请选择实验室实际拥有或准备采购的透镜焦距。")
 catalog_options=[50,75,100,125,150,200,250,300,400,500,600,750,1000,1250,1500,2000]
 f_catalog=st.multiselect("参与扫描的平凸透镜焦距 f_L / mm",catalog_options,default=[300,400,500,600,750,1000],help="只计算勾选的焦距；建议先选 4–6 个实际可用规格。")
 sc1,sc2=st.columns(2)
 d_scan=sc1.slider("透镜–凸面镜间距 d 范围 / mm",10,2000,(200,600),10)
 d_step=sc2.select_slider("d 扫描步长 / mm",options=[5,10,25,50,100],value=25)
 fc1,fc2,fc3=st.columns(3)
 target_cell_d=fc1.slider("目标入腔直径 D_cell / mm",.2,10.,(2.,3.),.1)
 min_overlap=fc2.slider("最低理想模式重叠 / %",0,100,60,5)
 min_safe=fc3.number_input("允许的最小光斑 / mm",.05,5.,.30,.05)
 d_count=int(np.floor((d_scan[1]-d_scan[0])/d_step))+1
 combination_count=len(f_catalog)*d_count
 st.write(f"本次预计计算：**{len(f_catalog)} 个焦距 × {d_count} 个间距 = {combination_count} 个组合**。页面最终只显示满足条件的前 10 个。")
 if st.button("扫描缩束参数并推荐",type="primary",use_container_width=True):
  if not f_catalog: st.warning("请至少选择一个实际透镜焦距。")
  else:
   with st.spinner("正在计算所选 f–d 组合…"):
    fvals=np.asarray(f_catalog,dtype=float)*1e-3
    dvals=np.arange(d_scan[0],d_scan[1]+.1,d_step)*1e-3
    st.session_state.reducer_scan=reducer_scan(fvals,dvals,d_input,wavelength,m2,f_reducer_mirror,mirror_to_cell,p_before,throughput,mode["q_cc"])
 if "reducer_scan" in st.session_state:
  rdf=st.session_state.reducer_scan
  if rdf.empty: st.warning("当前范围内没有可计算组合。")
  else:
   candidates=rdf[(rdf.D_min_mm>=min_safe)&
                  (rdf.D_mirror_mm<=reducer_aperture*1e3)&
                  (rdf.D_cell_mm.between(*target_cell_d))&
                  (rdf.mode_overlap_pct>=min_overlap)].copy()
   candidates["D_error_mm"]=(candidates.D_cell_mm-2*mode["w_cc"]*1e3).abs()
   candidates=candidates.sort_values(["mode_overlap_pct","D_error_mm"],ascending=[False,True])
   st.markdown(f"#### 推荐候选：{len(candidates)} 个组合通过筛选，仅显示前 10 个")
   show_cols=["f_lens_mm","d_mm","D_mirror_mm","D_cell_mm","D_min_mm","I_peak_TW_cm2","mode_overlap_pct","waist_before_cell"]
   if candidates.empty:
    st.warning("没有组合同时满足当前目标。建议依次放宽入腔直径范围、最低模式重叠或最小安全光斑。")
   else:
    st.dataframe(candidates[show_cols].head(10),width="stretch",hide_index=True)
   st.download_button("导出缩束扫描 CSV",rdf.to_csv(index=False).encode("utf-8-sig"),"input_reducer_scan.csv","text/csv")
 st.markdown("""#### 实验使用建议

- 先选择扫描表中模式重叠较高、`D_min` 不过小、凸面镜口径有足够裕量的组合。
- 调节 `d` 时，光斑直径和波前曲率会同时变化；只在卡片上看到 `D_cell≈D_CC` 并不代表真正匹配。
- 实验从低能量开始，通过烧纸/相机或 beam profiler 确认各平面的光斑，再逐级升能量。
- 如果真实输入不是准直光束，应补充输入波前曲率；当前第一版按 15 mm 准直 Gaussian 光束计算。
""")
with tabs[2]:
 st.markdown("### 腔内 Gaussian 参数")
 c1,c2,c3,c4=st.columns(4); c1.metric("最小直径",f"{mode['d_min']*1e3:.3f} mm"); c2.metric("最大直径",f"{mode['d_max']*1e3:.3f} mm")
 c3.metric("瑞利长度 Rayleigh range",f"{mode['rayleigh']:.4f} m"); c4.metric("理论 waist 位置",f"{mode['z_waist']:.4f} m")
 st.markdown("### 假设移除 CX 镜后的自由传播")
 if mode["z_waist"] > 0:
  z_end=max(length,mode["z_waist"]*1.08); z_free=np.linspace(0,z_end,700); q_free=mode["q_cc"]+z_free
  inv_free=1/q_free; w_free=np.sqrt(-m2*wavelength/(np.pi*np.imag(inv_free)))
  free_fig=go.Figure(go.Scatter(x=z_free,y=2e3*w_free,mode="lines",line=dict(width=3,color="#7c3aed"),name="无 CX 时 2w"))
  free_fig.add_vrect(x0=0,x1=length,fillcolor="rgba(37,99,235,.10)",line_width=0,annotation_text="实际腔体",annotation_position="top left")
  free_fig.add_vline(x=length,line_dash="dash",line_color="#dc2626",annotation_text="CX 实际位置")
  free_fig.add_vline(x=mode["z_waist"],line_dash="dot",line_color="#111827",annotation_text="理论 waist")
  free_fig.update_layout(xaxis_title="若无 CX 时的自由传播距离 z / m",yaxis_title="光束直径 2w / mm",height=420,margin=dict(l=30,r=20,t=30,b=30))
  st.plotly_chart(free_fig,width="stretch",key="free_beam")
  if mode["z_waist"]>=length: st.success(f"CX 位于 z={length:.3f} m，而理论 waist 在 z={mode['z_waist']:.3f} m。光束尚未到达 waist 就被 CX 反射，因此两镜间没有真实 waist。")
 else: st.info("理论 waist 位于 CC 参考平面之前。")
with tabs[3]:
 if uploaded:
  try: in_wl,in_spec=spectrum_from_upload(uploaded); st.info("已归一化实测光谱；因没有 FROG spectral phase，该输出仅用于展宽趋势估计，不是严格的 pulse propagation prediction。")
  except Exception as exc: st.error(str(exc)); in_wl,in_spec=gaussian_spectrum(spec_center*1e9,spec_fwhm)
 else: in_wl,in_spec=gaussian_spectrum(spec_center*1e9,spec_fwhm)
 rt_show=st.multiselect("显示 RT",list(range(0,max(4,rt)+1)),default=list(range(0,min(4,rt)+1)))
 if not rt_show:
  st.info("至少需要显示一条曲线；已自动显示 Input spectrum。")
  rt_show=[0]
 fig=go.Figure(); spectra={}
 for nrt in rt_show:
  if nrt==0: wl,sp=in_wl,in_spec; name="Input spectrum"
  else:
   out=spm_gaussian(tau,2*nrt*nl["b_pass"],wavelength); wl,sp=out["wavelength_nm"],out["spectrum"]; name=f"{nrt} RT"
  spectra[name]=(wl,sp); fig.add_trace(go.Scatter(x=wl,y=sp,name=name,line=dict(width=2.5)))
 visible_wavelengths=[]
 for wl,sp in spectra.values():
  mask=np.asarray(sp)>=1e-4
  if np.any(mask): visible_wavelengths.extend(np.asarray(wl)[mask].tolist())
 if visible_wavelengths:
  xmin,xmax=min(visible_wavelengths),max(visible_wavelengths); pad=max(2.,.06*(xmax-xmin))
  spectral_range=[xmin-pad,xmax+pad]
 else: spectral_range=[spec_center*1e9-5*spec_fwhm,spec_center*1e9+5*spec_fwhm]
 fig.update_layout(title="输入与 SPM 输出光谱",xaxis=dict(title="波长 / nm",range=spectral_range),yaxis=dict(title="归一化强度",range=[0,1.05]),height=500,hovermode="x unified")
 st.plotly_chart(fig,width="stretch",key="spm_spectra")
 st.caption("未上传文件时，Input spectrum 自动使用左侧设置的 Gaussian 光谱中心与 FWHM。")
 final_name=list(spectra)[-1]; fwl,fsp=spectra[final_name]; tl=transform_limit(fwl,fsp)
 c1,c2,c3=st.columns(3); c1.metric("10% bandwidth",f"{bandwidth(fwl,fsp,.1):.2f} nm"); c2.metric("FWHM bandwidth",f"{bandwidth(fwl,fsp,.5):.2f} nm"); c3.metric("TL pulse duration",f"{tl['fwhm']*1e15:.2f} fs")
 tf=go.Figure(go.Scatter(x=tl["time"]*1e15,y=tl["intensity"])); tf.update_layout(title="Transform-limited temporal intensity",xaxis_title="时间 / fs",yaxis_title="归一化强度"); st.plotly_chart(tf,use_container_width=True)
 spec_df=pd.DataFrame({"wavelength_nm":fwl,"intensity":fsp}); st.download_button("导出输出光谱 CSV",spec_df.to_csv(index=False).encode("utf-8-sig"),"output_spectrum.csv","text/csv")
 st.warning("简化累积未包含完整的 pass-to-pass nonlinear beam reshaping；第一版仅作设计估算。")
with tabs[4]:
 st.subheader("腔体几何参数扫描 Geometry Scan")
 with st.expander("这部分在做什么？",expanded=True):
  st.markdown("""
- 扫描什么：程序在给定的 R_CC、R_CX 和镜间距 L 范围内自动尝试多组腔体。
- 保留什么：只保留稳定、光束直径位于目标范围、B/pass 合适并满足“无内部真实 waist”的组合。
- 怎么看：先看下方 Top 10 表格。D_CC/D_CX 是两镜光斑；B_pass_pi 是单程非线性相移；trace_half_abs 越远离 1，稳定裕量越大。
""")
 st.markdown("#### 第一步：设置允许扫描的腔体范围")
 a,b,c=st.columns(3)
 rcc_range=a.slider("R_CC / m",1.,10.,(2.,8.),.5); rcx_range=b.slider("R_CX / m",-10.,-1.,(-8.,-2.),.5); l_range=c.slider("L / m",.1,1.2,(.2,.8),.05)
 st.caption("例如 R_CC=2–8 m 表示尝试这个范围内的凹面镜；R_CX 必须为负值，因为它是凸面镜。")
 st.markdown("#### 第二步：设置实验上可以接受的结果")
 d1,d2,d3=st.columns(3); target_d=d1.slider("目标直径范围 / mm",.2,10.,(2.,3.),.1); target_b=d2.slider("B/pass 范围 / π",0.,1.,(.08,.18),.01); no_waist=d3.checkbox("无内部真实 waist",True)
 if st.button("开始扫描并给出 Top 10",type="primary",use_container_width=True):
  with st.spinner("正在扫描设计空间…"):
   rv=np.arange(rcc_range[0],rcc_range[1]+.01,.5); xv=np.arange(rcx_range[0],rcx_range[1]+.01,.5); lv=np.arange(l_range[0],l_range[1]+.001,.05)
   df=geometry_scan(rv,xv,lv,wavelength,energy*throughput,tau,n2,gas0.n0,rt); ranked=filter_and_rank(df,*target_d,*target_b,no_waist,lidt if lidt else None)
   st.session_state.scan_df=df; st.session_state.ranked=ranked
 if "scan_df" in st.session_state:
  df=st.session_state.scan_df; ranked=st.session_state.ranked
  if df.empty: st.warning("扫描范围内没有稳定设计。")
  else:
   st.markdown(f"#### 第三步：查看结果（找到 {len(df)} 个稳定组合，{len(ranked)} 个通过全部筛选）")
   if ranked.empty: st.warning("没有候选同时满足全部筛选条件，请放宽目标范围。")
   else:
    result_cols=["R_CC_m","R_CX_m","L_m","D_CC_mm","D_CX_mm","D_min_mm","B_pass_pi","B_total_pi","fluence_J_cm2","trace_half_abs","zSF_over_L","score"]
    st.dataframe(ranked[result_cols].head(10),width="stretch",hide_index=True)
    st.caption("优先选择 trace_half_abs 较小、zSF_over_L 较大且 score 较高的组合，再结合实验室实际镜片规格决定。")
    st.download_button("导出全部推荐 CSV",ranked.to_csv(index=False).encode("utf-8-sig"),"recommended_designs.csv","text/csv")
   with st.expander("高级：查看 R_CC–R_CX 热图",expanded=False):
    chosen_l=st.select_slider("选择热图 L / m",options=sorted(df.L_m.unique()),value=min(sorted(df.L_m.unique()),key=lambda v:abs(v-length)))
    metric_choice=st.selectbox("热图颜色表示",["B_pass_pi","D_min_mm","fluence_J_cm2","trace_half_abs"],format_func=lambda x:{"B_pass_pi":"B/pass / π","D_min_mm":"最小直径 / mm","fluence_J_cm2":"最大 fluence / J·cm⁻²","trace_half_abs":"稳定参数 |Tr/2|"}[x])
    plane=df[np.isclose(df.L_m,chosen_l)]; piv=plane.pivot(index="R_CX_m",columns="R_CC_m",values=metric_choice)
    st.plotly_chart(px.imshow(piv,origin="lower",aspect="auto",title=metric_choice,labels={"x":"R_CC / m","y":"R_CX / m","color":metric_choice}),width="stretch",key="cavity_scan_heatmap")
with tabs[5]:
 table=pd.DataFrame({"参数":["λ₀","缩束前 E","入腔 E","缩束段透过率","τ_FWHM","R_CC","R_CX","f_CC","f_CX","L","RT","D_CC","D_CX","Peak fluence CC","Peak fluence CX","B/pass","B total"],"数值":[f"{wavelength*1e9:.3f} nm",f"{energy*1e3:.4f} mJ",f"{energy*throughput*1e3:.4f} mJ",f"{throughput*100:.1f}%",f"{tau*1e15:.2f} fs",f"{rcc:.4f} m",f"{rcx:.4f} m",f"{rcc/2:.4f} m",f"{rcx/2:.4f} m",f"{length:.4f} m",str(rt),f"{2e3*mode['w_cc']:.4f} mm",f"{2e3*mode['w_cx']:.4f} mm",f"{nl['fluence_cc']/1e4:.5f} J/cm²",f"{nl['fluence_cx']/1e4:.5f} J/cm²",f"{nl['b_pass']/np.pi:.5f} π",f"{nl['b_total']/np.pi:.5f} π"]})
 st.dataframe(table,use_container_width=True,hide_index=True); st.download_button("导出参数表 CSV",table.to_csv(index=False).encode("utf-8-sig"),"experiment_parameters.csv","text/csv")
with tabs[6]:
 st.markdown(r"""### 符号约定与矩阵顺序
凹面镜（concave mirror）：$R>0$；凸面镜（convex mirror）：$R<0$。自由传播 $P(d)=\begin{bmatrix}1&d\\0&1\end{bmatrix}$，球面镜反射 $M(R)=\begin{bmatrix}1&0\\-2/R&1\end{bmatrix}$。

参考平面在 CC 反射后。完整往返（Round trip, RT）为 CC → 自由传播 L → CX 反射 → 自由传播 L → CC 反射，矩阵按光线经过顺序从右向左相乘：$M_{RT}=M_{CC}P(L)M_{CX}P(L)$。程序以 $|\mathrm{Tr}(M_{RT})/2|<1$ 为主要稳定判据；$g_1g_2$ 仅辅助显示。光束直径均指 $1/e^2$ intensity diameter，即 $2w$。one-way segment 指一次 CC→CX 或 CX→CC 的传播。

### 模型适用范围
**支持：** Paraxial ABCD、Gaussian eigenmode、off-axis ray propagation、mirror spot pattern、fluence、B-integral、simple SPM、zero-phase TL estimate。

**暂不支持：** full diffraction、Kerr lens beam reshaping、x-y-t coupling、plasma ionization/defocusing、full Raman response、full 3D NLSE、mirror aberrations、real coating spectral phase。

该网站用于几何设计、参数筛选和第一轮实验指导，不能取代最终 2D/3D nonlinear propagation simulation。Marburger 估算只用于快速风险判断，不能替代 2D/3D nonlinear propagation simulation。""")
