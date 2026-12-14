import io, json, zipfile, base64, html
from pathlib import Path
import cv2, joblib, numpy as np, pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from pipeline import predict_new_image, NAMA_CIRI

st.set_page_config(page_title="Thallus · Rumput laut",page_icon="🌿", layout="wide")
root=Path(__file__).resolve().parent
def view(markup):
    st.markdown(markup,unsafe_allow_html=True)
view('<style>'+(root/'style.css').read_text(encoding='utf8')+'</style>')
@st.cache_resource
def load():
    with zipfile.ZipFile(root/'model.zip') as z:
        pack=joblib.load(io.BytesIO(z.read('model_rumput_laut_revisi.joblib')))
        met=json.loads(z.read('metrik_holdout_test.json'))
        pred=pd.read_csv(z.open('prediksi_holdout_test.csv'))
        cv=pd.read_csv(z.open('ringkasan_nested_cv.csv')).set_index('konfigurasi')
    if list(pack['feature_names'])!=NAMA_CIRI or len(pred)!=met['n_test'] or not np.isclose((pred.kelas==pred.prediksi).mean(),met['accuracy']):
        raise ValueError("Periksa kecocokan model dan berkas evaluasi.")
    return pack,met,pred,cv
p,m,d,cv=load()
def pc(x):return f'{x:.2%}'.replace('.',',')
def title(name,note=''):
    view(f'<div class="title">{name}</div><div class="note">{note}</div>')
def steps(rows):
    view(''.join(f'<div class="strip"><span class="num">{i:02}</span><div><b>{a}</b><div class="note">{b}</div></div></div>' for i,(a,b) in enumerate(rows,1)))
def clear():
    st.session_state.demo=None
    st.session_state.n+=1
if 'demo' not in st.session_state:
    st.session_state.update(demo=None,n=0)
def example(j):
    clear()
    st.session_state.demo=j
a,b,c=st.columns([1,2.25,1])
with a:view("""<div class="brand"><svg viewBox="0 0 44 44"><circle cx="22" cy="22" r="22" fill="#0c5347"/><path d="M22 36 Q23 22 20 9M22 31 Q7 25 11 17 M22 25 Q35 20 32 10 M22 21 Q14 17 15 12 M22 32 Q31 31 34 23" stroke="#ceeb9d" stroke-width="3.5" fill="none" stroke-linecap="round"/></svg>Thallus</div>""")
with b:page=st.radio("Navigasi",["Analisis","Evaluasi","Metode"],horizontal=True,label_visibility="collapsed")
with c:view('<div class="tag group">PCD　/　Kelompok 5</div>')
if page=="Analisis":
    pic=base64.b64encode((root/'assets/laut.svg').read_bytes()).decode()
    src=st.session_state.get('file'+str(st.session_state.n))
    if not src and not st.session_state.demo:
        view(f"""<div class="hero" style="background-image:url(data:image/svg+xml;base64,{pic})"><div class="tag">Analisis citra　 /　 SVM</div><div class="heading">Kenali kondisi<br><em>rumput laut.</em></div><div class="intro">Unggah foto untuk melihat hasil klasifikasi dan bagian rumput laut yang dianalisis model.</div></div>""")
    a,b=st.columns([1.04,1],gap="medium")
    with a,st.container(key="upload"):
        title('Unggah foto','Pilih satu objek rumput laut di tengah bingkai.')
        up=st.file_uploader('Pilih foto',type=['jpg','jpeg','png','webp'],key='file'+str(st.session_state.n),label_visibility="collapsed")
        st.caption('JPG, PNG atau WebP　·　Maks. 12 MB')
    with b,st.container(key="samples"):
        title('Coba foto contoh','Pilih salah satu foto dari data uji untuk melihat hasilnya.')
        for j,col in enumerate(st.columns(3),1):
            col.image(str(root/f'assets/{j}.png'),width='stretch')
            col.button(f'Foto 0{j}  ↗',key=f's{j}',on_click=example,args=(j,),width='stretch')
    demo=st.session_state.demo
    if up or demo:
        try:
            raw=up.getvalue() if up else (root/f'assets/{demo}.png').read_bytes()
            with Image.open(io.BytesIO(raw)) as im:
                if im.width*im.height>30000000 or min(im.size)<16:
                    raise ValueError("Gunakan foto berukuran 16 piksel per sisi atau lebih, maksimal 30 megapiksel.")
                rgb=np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            pred,score,pre,mask,edge,feat=predict_new_image(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),p)
            good=pred=='sehat'
            label='Sehat' if good else 'Tidak sehat'
            accent='#176851' if good else '#ab4d28'
            coverage=(mask>0).mean()
            with st.container(key='output'):
                left,right=st.columns([1,2],gap='medium')
                left.image(rgb,caption='Foto masukan',width='stretch')
                with right:
                    view(f'<div class="tag">Hasil klasifikasi</div><div class="big" style="color:{accent}">{label}</div>')
                    st.caption(f'Skor keputusan SVM {score:+.3f}　·　Cakupan mask {coverage:.1%}')
                    if not .02<=coverage<=.98:st.warning('Cakupan mask ekstrem. Periksa area putih dan coba potongan foto lain.')
                    for col,arr,name in zip(st.columns(3),[pre[:,:,::-1],mask,edge],['Praproses','Mask objek','Tepi Canny']):
                        col.image(np.ascontiguousarray(arr),caption=name,width='stretch')
                    st.caption('Periksa apakah area putih pada mask mengikuti rumput laut. Skor SVM menunjukkan posisi terhadap batas kelas, bukan persentase keyakinan.')
                if not up:st.info('Label data uji untuk foto ini adalah **'+('sehat' if demo==1 else 'tidak sehat')+'**.')
                st.caption('Model hanya mengenali dua kelas rumput laut. Foto objek lain juga dapat menerima label.')
                table=pd.DataFrame({'Jenis':['Warna']*12+['Tekstur']*19+['Bentuk']*8,'Fitur':NAMA_CIRI,'Nilai':[feat[k] for k in NAMA_CIRI]})
                with st.expander('Lihat 39 fitur citra'):st.dataframe(table,hide_index=True,width='stretch')
                a,b=st.columns(2)
                a.download_button('Unduh hasil dan fitur (.csv)',table.assign(prediksi=pred,skor=score,cakupan_mask=coverage).to_csv(index=False).encode('utf-8-sig'),'hasil_thallus.csv','text/csv')
                b.button('Mulai ulang',on_click=clear)
        except (ValueError,OSError,Image.DecompressionBombError,cv2.error) as exc:
            st.warning(f'Foto belum dapat dianalisis. {exc}')
            st.button('Mulai ulang',on_click=clear)
elif page=='Evaluasi':
    view('<div class="big">Seberapa tepat prediksinya?</div>')
    st.write(f"Model mengklasifikasikan **{int((d.kelas==d.prediksi).sum())} dari {len(d)} foto** dengan benar pada pengujian internal.")
    view('<div class="grid">'+''.join(f'<div class="stat"><div class="note">{a}</div><div class="big">{pc(m[k])}</div></div>' for a,k in [('Akurasi','accuracy'),('Presisi makro','precision_macro'),('Recall makro','recall_macro'),('F1 makro','macro_f1')])+'</div>')
    a,b=st.columns(2)
    with a,st.container(key='conf'):
        title('Matriks klasifikasi','Baris menunjukkan label asli. Kolom menunjukkan prediksi.')
        names=['sehat','tidak_sehat']
        matrix=pd.crosstab(d.kelas,d.prediksi).reindex(index=names,columns=names,fill_value=0)
        view('<div class="matrix"><span></span><span>Sehat</span><span>Tidak sehat</span>'+''.join('<span>'+k.replace('_',' ').capitalize()+'</span>'+''.join('<b class="'+('hit' if k==l else '')+'">'+str(matrix.loc[k,l])+'</b>' for l in names) for k in names)+'</div>')
        st.caption('Hijau menunjukkan prediksi benar. Jingga menunjukkan kesalahan.')
    with b,st.container(key='steps'):
        title('Validasi silang','Rerata lima lipatan luar pada data pengembangan.')
        for key,name in [('SVM_baseline_unweighted','SVM tanpa bobot'),('SVM_class_weight_balanced','SVM berbobot'),('kNN_all_features','KNN')]:
            row=cv.loc[key]
            st.progress(float(row.accuracy_mean),text=f'{name}  ·  Akurasi {pc(row.accuracy_mean)}  ·  F1 {pc(row.macro_f1_mean)}')
    st.caption('Hasil berasal dari satu koleksi citra. Kinerja pada lokasi dan sesi pemotretan baru belum diuji secara independen.')
    with st.expander('Perbandingan model dan kombinasi fitur'):st.dataframe(cv,width='stretch')
else:
    view('<div class="big">Dari foto ke prediksi</div>')
    st.write('Model memisahkan rumput laut sehat dan tidak sehat. Kelas tidak sehat mencakup ice-ice dan kerak bryozoan.')
    with st.container(key='steps'):
        steps([('Praproses','Rasio gambar dipertahankan di dalam bingkai 128 × 128 piksel. Filter median menangani derau impuls dan CLAHE meningkatkan kontras lokal.'),
        ('Segmentasi','K-Means memisahkan dua klaster warna LAB. Posisi tengah dan tepi membantu memilih objek. Opening dan closing merapikan mask.'),
        ('Fusi 39 fitur','Model memadukan 12 fitur warna HSV dan LAB, 19 fitur tekstur dari LBP, GLCM dan kepadatan tepi Canny, serta 8 fitur bentuk.'),
        ('Klasifikasi','SVM kernel RBF menggunakan C = 1 dan gamma = 0,01. Imputasi median dan standardisasi dipelajari dari data latih.'),
        ('Evaluasi','Sebanyak 783 citra digunakan untuk pengembangan dan 182 untuk pengujian. Validasi berkelompok memakai 5 lipatan luar dan 3 lipatan dalam.')])
    st.info('Jika tangan, tali atau jaring memenuhi foto, mask dapat memilih bagian latar. Periksa mask sebelum menafsirkan hasil.')
view('<div class="foot"><span>Thallus　 /　 Kelompok 5</span><span>Pengolahan Citra Digital</span></div>')
