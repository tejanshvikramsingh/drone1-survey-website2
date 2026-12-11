import streamlit as st
import cv2, numpy as np
from io import BytesIO
from datetime import datetime
from PIL import Image
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as PDFImage, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import mm

st.set_page_config(page_title='Drone Survey', page_icon='🛩️', layout='wide')
st.title('🛩️ Drone Survey & Agricultural Land Analysis')
st.caption('Upload aerial images • Attempt image stitching • Review indicators • Generate a PDF report')
st.warning('This starter creates an image panorama, not necessarily a georeferenced orthomosaic. Land area and elevation are not inferred from ordinary RGB photographs.')
with st.sidebar:
    st.header('Survey details')
    project=st.text_input('Project / field name','Agricultural Field Survey')
    location=st.text_input('Location','Not provided')
    survey_date=st.date_input('Survey date',datetime.now().date())
    operator=st.text_input('Operator','Project team')
if 'imgs' not in st.session_state: st.session_state.imgs=[]
if 'pano' not in st.session_state: st.session_state.pano=None
if 'quality' not in st.session_state: st.session_state.quality=None

def graph_png(vals, labels):
    fig,ax=plt.subplots(figsize=(6,2.8)); ax.bar(labels,vals); ax.set_ylim(0,100)
    ax.set_ylabel('Indicator (0–100)'); ax.set_title('Preliminary image indicators'); ax.grid(axis='y',alpha=.25)
    fig.tight_layout(); b=BytesIO(); fig.savefig(b,format='png',dpi=140); plt.close(fig); b.seek(0); return b

def make_pdf():
    b=BytesIO(); doc=SimpleDocTemplate(b,pagesize=A4,leftMargin=16*mm,rightMargin=16*mm)
    styles=getSampleStyleSheet(); story=[Paragraph('Drone Survey Report',styles['Title']),Spacer(1,10)]
    rows=[['Project',project],['Location',location],['Date',str(survey_date)],['Operator',operator],['Images',str(len(st.session_state.imgs))],['Processing','OpenCV panorama stitching']]
    t=Table(rows,colWidths=[40*mm,125*mm]); t.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.4,colors.grey),('BACKGROUND',(0,0),(0,-1),colors.HexColor('#e7efec')),('PADDING',(0,0),(-1,-1),6)])); story += [t,Spacer(1,12)]
    story += [Paragraph('Survey overview',styles['Heading2']),Paragraph('This report summarizes the images and processing completed in this prototype. Results depend on image overlap, camera angle, lighting and image quality.',styles['BodyText']),Spacer(1,10)]
    if st.session_state.quality:
        q=st.session_state.quality
        story += [Paragraph('Image-quality indicators',styles['Heading2']),Paragraph(f"Average Laplacian sharpness: {q['sharp']:.2f}. Preliminary heuristic indicator: {q['score']:.1f}/100. This is not a probability or validated map-accuracy score.",styles['BodyText']),Spacer(1,8)]
    if st.session_state.pano is not None:
        ok,enc=cv2.imencode('.jpg',st.session_state.pano)
        if ok:
            im=Image.open(BytesIO(enc.tobytes())); im.thumbnail((1400,900)); tmp=BytesIO(); im.save(tmp,format='JPEG'); tmp.seek(0)
            story += [Paragraph('Stitched panorama',styles['Heading2']),PDFImage(tmp,width=170*mm,height=min(100*mm,170*mm*im.height/im.width)),Spacer(1,8)]
    story += [Paragraph('Terrain analysis',styles['Heading2']),Paragraph('No terrain classification or elevation statistics are reported because no validated georeferenced elevation model has been processed.',styles['BodyText']),Spacer(1,8)]
    story += [Paragraph('Limitations',styles['Heading2']),Paragraph('OpenCV panorama stitching is not equivalent to photogrammetric orthomosaic generation. This report does not claim measured land area, elevation accuracy, ground sampling distance or positional accuracy.',styles['BodyText'])]
    doc.build(story); b.seek(0); return b

t1,t2,t3=st.tabs(['Upload & Stitch','Results','PDF Report'])
with t1:
    ups=st.file_uploader('Upload overlapping JPG/JPEG/PNG drone photos',type=['jpg','jpeg','png'],accept_multiple_files=True)
    if ups:
        decoded=[]
        for f in ups:
            arr=cv2.imdecode(np.frombuffer(f.getvalue(),np.uint8),cv2.IMREAD_COLOR)
            if arr is not None: decoded.append(arr)
        st.session_state.imgs=decoded; st.write(f'{len(decoded)} image(s) loaded.')
        cols=st.columns(min(4,len(ups)))
        for i,f in enumerate(ups[:4]):
            with cols[i]: st.image(f,caption=f.name,use_container_width=True)
        if len(decoded)>=2 and st.button('Stitch images',type='primary'):
            with st.spinner('Matching features and stitching. Please wait...'):
                resized=[]
                for im in decoded:
                    h,w=im.shape[:2]; scale=min(1,1600/max(h,w))
                    if scale<1: im=cv2.resize(im,(int(w*scale),int(h*scale)))
                    resized.append(im)
                try:
                    stitcher=cv2.Stitcher_create(cv2.Stitcher_SCANS); status,pano=stitcher.stitch(resized)
                    if status==cv2.Stitcher_OK: st.session_state.pano=pano; st.success('Stitching completed.')
                    else: st.session_state.pano=None; st.error(f'Stitching failed (OpenCV status {status}). Try images with more overlap and similar camera angles.')
                    sharp=float(np.mean([cv2.Laplacian(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var() for x in resized]))
                    sharp_ind=min(100,sharp/5); count_ind=min(100,len(resized)*12.5)
                    st.session_state.quality={'sharp':sharp,'score':.7*sharp_ind+.3*count_ind,'sharp_ind':sharp_ind,'count_ind':count_ind}
                except Exception as e: st.error(str(e))
    if st.session_state.pano is not None:
        st.subheader('Stitched panorama'); st.image(cv2.cvtColor(st.session_state.pano,cv2.COLOR_BGR2RGB),use_container_width=True)
        ok,enc=cv2.imencode('.jpg',st.session_state.pano)
        if ok: st.download_button('Download panorama',enc.tobytes(),'stitched_panorama.jpg','image/jpeg')
with t2:
    a,b,c=st.columns(3); a.metric('Images loaded',len(st.session_state.imgs)); b.metric('Stitching','Complete' if st.session_state.pano is not None else 'Pending')
    c.metric('Heuristic indicator',f"{st.session_state.quality['score']:.0f}/100" if st.session_state.quality else 'Unavailable')
    if st.session_state.quality:
        st.caption('A simple heuristic based on sharpness and image count; not validated survey accuracy.')
        st.pyplot(graph_png([st.session_state.quality['sharp_ind'],st.session_state.quality['count_ind']],['Sharpness','Image count']))
    else: st.info('Upload and process images to see indicators.')
with t3:
    st.write('The PDF includes survey details, available image indicators, stitched panorama and limitations.')
    if st.button('Prepare PDF report',type='primary'): st.session_state.pdf=make_pdf()
    if 'pdf' in st.session_state: st.download_button('Download PDF report',st.session_state.pdf,f'drone_survey_{survey_date}.pdf','application/pdf')
st.caption('Prototype: session uploads are temporary. Download outputs before closing the app.')
