import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    st.set_page_config(page_title="MERAL Simülasyon Laboratuvarı", layout="wide")
except Exception:
    pass

M_P, C, L_LHC, RHO = 0.9382720813, 299_792_458.0, 26_658.883, 2_803.95

TXT = {}
TXT["halka"] = """
LHC'de protonlar tek bir sürekli akış halinde değil, 'demet' (bunch) adı verilen yaklaşık 10 santimetre uzunluğunda paketler halinde hareket eder. Halkada birbirine ters yönde dönen iki ışın borusu vardır: Işın 1 saat yönünde, Işın 2 saat yönünün tersine döner. Animasyondaki kırmızı ve mavi noktalar bu demet trenlerini temsil eder; gerçekte her ışında 2808'e kadar demet bulunur ve demetler arası mesafe yaklaşık 25 nanosaniyedir. Halka dört büyük deneyin bulunduğu noktada kesişir: ATLAS, CMS, ALICE ve LHCb. Demetler yalnızca bu noktalarda aynı hat üzerine gelir ve çarpışır; diğer yerlerde ışınlar birbirinden bağımsız borulardan geçer. Gerçek ışın 26,7 km uzunluğundaki halkayı yaklaşık 89 mikrosaniyede bir tur atar, yani saniyede 11 245 tur. Bu hız insan gözüyle izlenemeyeceği için animasyon milyonlarca kat yavaşlatılmıştır; ekrandaki hareket yalnızca yönü ve çarpışma geometrisini göstermek içindir. Demetlerin halka içinde kalmasını dipol mıknatıslar (bükme), odaklanmasını ise kuadrupol mıknatıslar sağlar. Çarpışma noktasında demetler birkaç on mikrometre çapına sıkıştırılır; böylece iki demet kesiştiğinde yüz milyarlarca protondan yalnızca onlarcası gerçekten etkileşir. Bu durum 'pile-up' denen olguya, yani aynı anda onlarca çarpışmanın tek bir olayda görülmesine yol açar ve analizleri zorlaştırır. Animasyonu oynatıp durdurarak demetlerin nasıl birbirine yaklaştığını inceleyebilir, kaydırıcıyla belirli bir andaki konumlarını görebilirsiniz.
"""
TXT["bbe"] = """
Bu grafik, protonları dairesel bir yörüngede tutmak için gereken dipol mıknatıs alanını gösterir. Temel ilke Lorentz kuvvetidir: manyetik alan hareket yönüne dik bir kuvvet uygular ve bu kuvvet merkezcil kuvvet görevi görür. Bunu eşitlediğimizde p = q·B·ρ bağıntısı çıkar; pratik birimlerde B[T] = p[GeV/c] / (0,2998·ρ[m]). LHC'de bükülme yarıçapı yaklaşık 2804 m olduğundan 7 TeV'lik bir proton için 8,33 tesla gerekir; bu, Dünya'nın manyetik alanının yaklaşık 170 000 katıdır. Alan ışın enerjisiyle doğrusal arttığı için hızlandırıcının maksimum enerjisini mıknatıs teknolojisi belirler. LHC'nin 1232 dipolü, 1,9 K'ye (−271,3 °C) soğutulmuş süperakışkan helyum içindeki niyobyum-titanyum süper iletken sargılardır ve yaklaşık 11 800 amper akım taşırlar. Lorentz faktörü γ = E/(m·c²), enerjinin durgun kütle enerjisine oranıdır; 7 TeV'de γ ≈ 7460 olur. Hız β = √(1 − 1/γ²) ile bulunur ve ışık hızına o kadar yakındır ki fark yalnızca birkaç metre bölü saniyedir; enerji arttıkça hız hemen hiç değişmez, artan şey momentum ve enerjidir. Protonların elektron yerine kullanılmasının nedeni senkrotron ışımasıdır: dairesel hareketteki kayıp (E/m)⁴ ile orantılıdır, dolayısıyla aynı enerjide bir elektron protondan yaklaşık 10¹³ kat fazla enerji kaybeder. Kırmızı nokta seçtiğiniz enerjiyi gösterir; kaydırıcıyı oynatarak alanın nasıl değiştiğini izleyin.
"""
TXT["tablo1"] = """
Bu tablo, seçtiğiniz enerji ve ışıklılık değerlerine göre LHC'nin temel işletme parametrelerini hesaplar. Demet sayısı ve demet başına proton sayısı (yaklaşık 1,15×10¹¹) birlikte ışında depolanan enerjiyi belirler. Bu enerji 7 TeV'de yaklaşık 360 megajuldür; yani 400 tonluk bir trenin saatte 150 km hızdaki kinetik enerjisine ya da yaklaşık 85 kg TNT'ye eşdeğerdir. Bu nedenle ışının güvenli biçimde yönetilmesi (kolimatörler, ışın boşaltma sistemi) en az hızlandırma kadar önemlidir. Ani ışıklılık L, birim alan ve zamanda kaç demet geçişi olduğunu ölçer; bir sürecin olay hızı R = L·σ formülüyle bulunur, burada σ tesir kesitidir. Toplam inelastik proton-proton tesir kesiti yaklaşık 80 milibarn (8×10⁻²⁶ cm²) olduğundan 2×10³⁴ cm⁻²s⁻¹ ışıklılıkta saniyede yaklaşık 1,6 milyar çarpışma oluşur. Bu çarpışmalar saniyede yaklaşık 28 milyon demet geçişine dağıldığı için her geçişte ortalama onlarca etkileşim görülür; bu sayıya 'pile-up' (μ) denir. Pile-up yüksek olduğunda ilgilenilen sert çarpışmayı yüzlerce yan parçacıktan ayırmak zorlaşır. Zaman içinde biriktirilen veriyi ise 'bütünleşik ışıklılık' (fb⁻¹) ile ifade ederiz; bir fb⁻¹, 10¹⁵ barn⁻¹'e denk gelir ve nadir süreçlerin kaç kez üretildiğini tahmin etmeyi sağlar. Tablodaki son sütun her değerin fiziksel anlamını özetler.
"""
TXT["olay"] = """
Bu animasyon, bir proton-proton çarpışmasından çıkan yüklü parçacıkların dedektörün enine düzleminde (ışın eksenine dik kesit) izlediği yolları gösterir. Dedektör içinde güçlü bir manyetik alan bulunur (CMS'te 3,8 T, ATLAS'ta 2 T) ve yüklü parçacıklar Lorentz kuvveti nedeniyle bükülür. Yörünge yarıçapı R[m] = pT[GeV] / (0,3·B[T]) formülüyle verilir; yani yüksek momentumlu parçacık neredeyse düz gider, düşük momentumlu parçacık ise sıkı bir spiral çizer. Bükülmenin yönü yükün işaretini, yarıçapı ise momentumu verir; gerçek dedektörlerde momentum ve yük tam olarak bu eğrilikten ölçülür. Renkli noktalar parçacıkların başlarıdır ve oynat düğmesi ya da kaydırıcıyla zamanda ilerler. Soluk çizgiler tüm yolu gösterir: mavi yumuşak, turuncu orta, kırmızı sert parçacıklardır. Kesikli daireler sırasıyla iz dedektörünü, elektromanyetik kalorimetreyi, hadron kalorimetreyi ve müon odalarını temsil eder. Sert çarpışmada üretilen kuark ve gluonlar hadronlaşarak 'jet' adı verilen dar parçacık demetleri oluşturur; bunlar animasyonda aynı doğrultuda giden iz grupları olarak görünür. Geri kalan çok sayıdaki düşük pT'li iz, 'altta yatan olay' ve yumuşak etkileşimlerden gelir. Bu bir oyuncak modeldir: ikincil bozunmalar, madde ile etkileşim ve gerçek hadronlaşma modelleri (Pythia'daki Lund sicim modeli gibi) dahil değildir, ancak geometri ve fizik ilkesi gerçektir.
"""
TXT["lego"] = """
Bu grafik 'lego grafiği' olarak bilinen kalorimetre görünümünün basit bir sürümüdür. Kalorimetreler parçacıkların enerjisini durdurarak ölçer: elektromanyetik kalorimetre elektron ve fotonları, hadron kalorimetre ise proton, nötron ve pion gibi hadronları yutar. Dedektörün silindirik yüzeyi açılıp düzleştirildiğinde iki koordinat kullanılır: azimut açısı φ (ışın etrafındaki açı) ve sözde-hızlılık η = −ln tan(θ/2). θ ışın ekseninden ölçülen kutupsal açıdır; η = 0 ışına dik, büyük |η| ise ışına yakın yönü gösterir. η kullanılır çünkü η farkları ışın doğrultusundaki Lorentz dönüşümlerinde değişmez; böylece iki parçacık arasındaki ΔR = √(Δη² + Δφ²) uzaklığı her çerçevede aynı kalır. Her hücrenin değeri o kulenin topladığı enine momentumdur. Jetler, birkaç komşu hücreyi aydınlatan yoğun tepeler olarak görünür; deneylerde bunlar anti-kT gibi algoritmalarla (genellikle R = 0,4 koni boyutuyla) gruplanır ve jet enerjisi yeniden oluşturulur. Altta yatan yumuşak olaylar ise düzgün, düşük bir zemin oluşturur. Üstteki metrikler iki önemli büyüklüğü verir: HT, tüm parçacıkların enine momentum toplamıdır ve olayın 'sertliğini' ölçer; MET (kayıp enine enerji) ise vektörel toplamın büyüklüğüdür. Gerçek analizlerde büyük MET, nötrino gibi dedektörde görünmeyen parçacıkların işaretidir ve W bozunumları ile karanlık madde aramalarında kritik rol oynar. 3B yüzey seçeneği aynı veriyi dağ manzarası olarak gösterir.
"""
TXT["tablo2"] = """
Tablo, olaydaki en yüksek enine momentumlu (pT) parçacıkları listeler; her satırda pT, sözde-hızlılık, azimut açısı, yük, enerji ve kökeni (jet ya da yumuşak) yer alır. Enerji, kütlesiz parçacık yaklaşımıyla E = pT·cosh η formülünden hesaplanır; boyuna momentum ise pz = pT·sinh η ile bulunur. Altındaki histogramlar olayın istatistiğini özetler. pT dağılımı logaritmik eksende çizilmiştir çünkü parçacık sayısı pT ile üstel ya da kuvvet yasası biçiminde hızla düşer: çok sayıda yumuşak parçacık (yaklaşık 0,5 GeV) ve çok az sayıda sert parçacık vardır. Sert kuyruk, kuark ve gluon saçılmalarının, yani yeni fizik aranan bölgenin izidir. η dağılımı ise yaklaşık düz bir 'plato' gösterir; bu, hızlılık platosu olarak bilinir ve parçacık üretiminin büyük ölçüde η'dan bağımsız olduğunu söyler. Gerçek verilerde plato kenarlarda azalır ve dedektör kabulü (iz dedektörlerinde yaklaşık |η| < 2,5) dağılımı kırpar. Bu tür tablolar ve histogramlar fizikçilerin 'olay seçimi' yaparken kullandığı kesimleri (örneğin pT > 20 GeV) anlamak için temeldir. Yandaki pT kesimi kaydırıcısını değiştirerek hangi parçacıkların analizde kalacağını ve gürültünün nasıl azaldığını deneyebilirsiniz. Her yeni olay düğmesi farklı bir rastgele tohum üretir; büyük sayılar yasası nedeniyle ortalama dağılımlar benzer kalır, ayrıntılar ise her olayda değişir.
"""
TXT["kutle"] = """
Bu grafik, iki bozunum ürününden hesaplanan değişmez kütle dağılımını gösterir. Bir parçacık (Z bozonu ya da Higgs) kısa sürede iki parçacığa bozunduğunda onu doğrudan göremeyiz; yalnızca ürünleri (iki müon ya da iki foton) ölçülür. Ürünlerin dört-momentumları toplanırsa m² = (E₁ + E₂)² − |p₁ + p₂|² bağıntısıyla ana parçacığın kütlesi bulunur; kütlesiz iki parçacık için bu, m² = 2·pT₁·pT₂·(cosh Δη − cos Δφ) olur. Aynı ana parçacıktan gelen ürünlerde bu değer hep aynı kütleye çıkar ve histogramda tepe oluşturur; ilgisiz parçacık çiftlerinde ise geniş ve düzgün bir arka plan (fon) oluşur. Tepenin genişliği iki etkenin birleşimidir: Breit–Wigner biçimli doğal genişlik Γ (belirsizlik ilkesi nedeniyle ömür τ = ħ/Γ ile ilişkilidir; Z için Γ ≈ 2,5 GeV, yani ömür yaklaşık 10⁻²⁵ s) ve dedektörün ölçüm çözünürlüğü (Gauss). Higgs'in doğal genişliği yalnızca yaklaşık 4 MeV'dir, bu yüzden gözlenen genişlik tamamen çözünürlükten gelir; iyi bir kalorimetre keşif için bu yüzden kritiktir. Animasyon, veri toplandıkça histogramın nasıl şekillendiğini gösterir: az olayla tepe gürültünün içinde kaybolur, olay sayısı arttıkça belirginleşir. 4 Temmuz 2012'de ATLAS ve CMS, 125 GeV civarında benzer bir tepeyi (özellikle H→γγ ve H→ZZ→4ℓ kanallarında) 5σ düzeyinde duyurdu. Kırmızı sinyal ve mavi fon üst üste istiflenmiştir.
"""
TXT["kesif"] = """
Bu bölüm bir gözlemin ne zaman 'keşif' sayılacağını gösterir. Sinyal olay sayısı S ve fon olay sayısı B olduğunda, basit bir anlamlılık ölçüsü Z ≈ S/√B'dir. Fon istatistiksel olarak Poisson dalgalanması gösterdiğinden fonun belirsizliği √B kadardır; sinyal bu dalgalanmadan ne kadar büyükse o kadar ikna edicidir. Veri miktarını (bütünleşik ışıklılığı) k kat artırırsak hem S hem B k ile çarpılır ve Z, √k ile büyür; bu yüzden anlamlılık eğrisi bir karekök eğrisidir. Parçacık fiziğinde 3σ 'kanıt' düzeyidir (rastlantıyla oluşma olasılığı yaklaşık %0,13), 5σ ise 'keşif' eşiğidir (p ≈ 3×10⁻⁷, yani yaklaşık 3,5 milyonda bir). Bu katı eşik, çok sayıda histogram ve aralık tarandığında yanlış pozitiflerin kaçınılmaz olarak çıkması ('başka yere bakma' ya da look-elsewhere etkisi) nedeniyle seçilmiştir; tarihte 3σ düzeyinde görünüp sonradan kaybolan birçok sinyal vardır, örneğin 2015'teki 750 GeV foton çifti fazlalığı. Tablodaki 'Durum' sütunu bu eşiklere göre yorum yapar. Gerçek analizlerde basit S/√B yerine, sistematik belirsizlikleri ve tepe şeklini içeren 'profil olabilirlik oranı' kullanılır; ayrıca enerji ölçeği, verimlilik ve fon modeli belirsizlikleri hesaba katılır. Çözünürlük kaydırıcısını değiştirerek, daha iyi çözünürlüğün neden aynı veriyle daha yüksek anlamlılık verdiğini görebilirsiniz.
"""
TXT["sm"] = """
Standart Model, bilinen temel parçacıkları ve onları yöneten üç kuvveti (elektromanyetik, zayıf, güçlü) tanımlayan kuramdır. Madde parçacıkları fermiyonlardır ve spinleri 1/2'dir: altı kuark (u, d, s, c, b, t) ve altı lepton (e, μ, τ ile üç nötrino). Bunlar üç 'nesil' halinde gruplanır; nesil arttıkça parçacıklar ağırlaşır ve kararsızlaşır, bu yüzden gündelik madde yalnızca ilk nesilden (u, d, e) oluşur. Kuvvet taşıyıcıları spini 1 olan ayar bozonlarıdır: foton (elektromanyetik), W⁺, W⁻ ve Z (zayıf) ile sekiz gluon (güçlü). Higgs bozonu spini 0 olan skaler bir parçacıktır ve Higgs alanı aracılığıyla W, Z ve fermiyonlara kütle kazandırır; 2012'de LHC'de bulunması modelin son eksik parçasıydı. Tablodaki kütleler çok geniş bir aralığa yayıldığı için grafik logaritmik eksende çizilmiştir: yukarı kuark yaklaşık 2 MeV iken üst kuark yaklaşık 173 GeV'dir, yani yaklaşık 80 bin kat ağırdır; bu büyük hiyerarşinin nedeni hâlâ bilinmemektedir. Standart Model her şeyi açıklamaz: karanlık maddeyi, madde-karşıtmadde asimetrisini, nötrino kütlelerinin kökenini ve kütle çekimini içermez; ayrıca Higgs kütlesinin neden bu kadar küçük kaldığı sorusu (hiyerarşi problemi) açıktır. LHC'nin amacı hem bu modeli hassas biçimde sınamak hem de ötesine işaret eden sapmaları aramaktır.
"""


def info(key):
    with st.popover("Açıklama (ayrıntılı)"):
        st.markdown(TXT[key])


def add_anim(fig, names, dur=60):
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=-0.12, xanchor="left", buttons=[
            dict(label="Oynat", method="animate", args=[None, dict(
                frame=dict(duration=dur, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
            dict(label="Durdur", method="animate", args=[[None], dict(
                frame=dict(duration=0, redraw=False), mode="immediate")])])],
        sliders=[dict(x=0.2, len=0.8, y=-0.05, currentvalue=dict(visible=False), steps=[
            dict(method="animate", label=str(i), args=[[n], dict(
                mode="immediate", frame=dict(duration=0, redraw=True))]) for i, n in enumerate(names)])])


st.title("MERAL Simülasyon Laboratuvarı")
st.caption("Animasyonlu hızlandırıcı • çarpışma olayı • değişmez kütle • Standart Model")
tab1, tab2, tab3, tab4 = st.tabs(["Hızlandırıcı", "Çarpışma Olayı", "Değişmez Kütle & Keşif", "Standart Model"])

with tab1:
    ca, cb = st.columns(2)
    E_tev = ca.slider("Demet enerjisi (TeV / proton)", 0.45, 7.5, 6.8, 0.05)
    lumi = cb.select_slider("Ani ışıklılık (cm⁻² s⁻¹)", [1e33, 5e33, 1e34, 2e34], value=2e34,
                            format_func=lambda v: f"{v:.0e}")
    E = E_tev * 1000.0
    gamma = E / M_P
    beta = np.sqrt(1 - 1 / gamma**2)
    p = np.sqrt(E**2 - M_P**2)
    B = p / (0.299792458 * RHO)
    f_rev = beta * C / L_LHC
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("√s", f"{2 * E_tev:.1f} TeV")
    m2.metric("γ", f"{gamma:,.0f}")
    m3.metric("Dipol alanı", f"{B:.2f} T")
    m4.metric("Dönüş frekansı", f"{f_rev:,.0f} Hz")

    st.subheader("Demetlerin halkada dolaşımı (yavaşlatılmış)")
    n_b, nf = 12, 72
    base = np.arange(n_b) * 2 * np.pi / n_b
    th = np.linspace(0, 2 * np.pi, 300)
    ips = {"ATLAS": 90, "ALICE": 45, "CMS": -90, "LHCb": 135}

    def beams(k):
        s = (2 * np.pi / n_b) * k / nf
        a1, a2 = base + s, -(base + s)
        return (1.05 * np.cos(a1), 1.05 * np.sin(a1)), (0.95 * np.cos(a2), 0.95 * np.sin(a2))

    b1, b2 = beams(0)
    figr = go.Figure()
    figr.add_scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#999", width=8), hoverinfo="skip", name="Halka")
    figr.add_scatter(x=b1[0], y=b1[1], mode="markers", marker=dict(size=11, color="#e8413c"), name="Işın 1 (saat yönü)")
    figr.add_scatter(x=b2[0], y=b2[1], mode="markers", marker=dict(size=11, color="#2b7de9"), name="Işın 2 (ters yön)")
    figr.add_scatter(x=[np.cos(np.radians(a)) for a in ips.values()], y=[np.sin(np.radians(a)) for a in ips.values()],
                     mode="markers+text", text=list(ips), textposition="top center",
                     marker=dict(size=16, color="gold", line=dict(color="black", width=1.5)), name="Deneyler")
    figr.frames = [go.Frame(data=[go.Scatter(x=beams(k)[0][0], y=beams(k)[0][1]),
                                  go.Scatter(x=beams(k)[1][0], y=beams(k)[1][1])],
                            traces=[1, 2], name=str(k)) for k in range(nf)]
    figr.update_layout(height=520, xaxis=dict(visible=False, range=[-1.4, 1.4]),
                       yaxis=dict(visible=False, scaleanchor="x", range=[-1.3, 1.3]), margin=dict(t=10, b=60))
    add_anim(figr, [str(k) for k in range(nf)], 40)
    st.plotly_chart(figr, use_container_width=True)
    info("halka")

    st.subheader("Gerekli dipol alanı")
    Ea = np.linspace(0.45, 7.5, 200)
    pa = np.sqrt((Ea * 1000) ** 2 - M_P**2)
    figb = go.Figure()
    figb.add_scatter(x=Ea, y=pa / (0.299792458 * RHO), name="B(E)", line=dict(width=3))
    figb.add_scatter(x=[E_tev], y=[B], mode="markers", marker=dict(size=14, color="red"), name="Seçili")
    figb.update_layout(xaxis_title="Demet enerjisi (TeV)", yaxis_title="B (T)", height=350)
    st.plotly_chart(figb, use_container_width=True)
    info("bbe")

    st.subheader("LHC işletme parametreleri")
    stored = 2808 * 1.15e11 * E * 1.602176634e-10 / 1e6
    rate = lumi * 80e-27
    mu = rate / (2544 * f_rev)
    tab = pd.DataFrame([
        ("Halka çevresi", "26 658,9 m", "Toplam yörünge uzunluğu"),
        ("Dipol mıknatıs sayısı", "1232", "Her biri ≈14,3 m; protonları bükerler"),
        ("Dipol alanı", f"{B:.2f} T", "Seçili enerji için gerekli alan"),
        ("Demet sayısı / ışın", "2808", "25 ns aralıklı proton paketleri"),
        ("Proton / demet", "≈1,15×10¹¹", "Nominal değer"),
        ("Depolanan enerji / ışın", f"{stored:.0f} MJ", f"≈ {stored / 4.184:.0f} kg TNT"),
        ("Çarpışma hızı", f"{rate:.2e} /s", "R = L·σ, σ_inel ≈ 80 mb"),
        ("Ortalama pile-up μ", f"{mu:.0f}", "Demet geçişi başına etkileşim"),
        ("Dönüş frekansı", f"{f_rev:,.1f} Hz", "Işın 89 µs'de bir tur atar"),
    ], columns=["Parametre", "Değer", "Anlamı"])
    st.dataframe(tab, use_container_width=True, hide_index=True)
    info("tablo1")

def iz(pt, phi0, q, B_t, r_max):
    R = pt / (0.3 * B_t)
    s = np.linspace(0, 6.0, 300)
    ds = s[1] - s[0]
    phi = phi0 - q * s / R
    x, y = np.cumsum(np.cos(phi)) * ds, np.cumsum(np.sin(phi)) * ds
    out = np.where(np.hypot(x, y) > r_max)[0]
    k = out[0] + 1 if len(out) else len(x)
    return x[:k], y[:k]


def olay_uret(sqrt_s, mean_pt, n_jet, seed):
    rng = np.random.default_rng(int(seed))
    n = rng.poisson(20 * (sqrt_s / 0.9) ** 0.25)
    pt = rng.gamma(2.0, mean_pt / 2.0, n) + 0.1
    eta = rng.uniform(-2.5, 2.5, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    jet = np.zeros(n, bool)
    for _ in range(n_jet):
        pj, fj, ej = 25 + rng.exponential(50), rng.uniform(-np.pi, np.pi), rng.uniform(-2, 2)
        k = rng.poisson(10) + 4
        pt = np.append(pt, rng.dirichlet(np.ones(k)) * pj)
        phi = np.append(phi, fj + rng.normal(0, 0.1, k))
        eta = np.append(eta, ej + rng.normal(0, 0.1, k))
        jet = np.append(jet, np.ones(k, bool))
    q = rng.choice([-1, 1], len(pt))
    return pd.DataFrame({"pT (GeV)": pt, "η": eta, "φ": phi, "yük": q, "E (GeV)": pt * np.cosh(eta),
                         "köken": np.where(jet, "jet", "yumuşak")})


with tab2:
    if "seed" not in st.session_state:
        st.session_state.seed = 42
    left, right = st.columns([1, 3])
    with left:
        sqrt_s2 = st.slider("√s (TeV)", 0.9, 14.0, 13.6, 0.1)
        mean_pt = st.slider("Ort. yumuşak pT (GeV)", 0.3, 1.5, 0.6, 0.05)
        n_jet = st.slider("Sert jet sayısı", 0, 6, 2)
        B_det = st.slider("Dedektör alanı (T)", 0.5, 4.0, 3.8, 0.1)
        pt_cut = st.slider("pT kesimi (GeV)", 0.1, 5.0, 0.5, 0.1)
        if st.button("Yeni olay"):
            st.session_state.seed = int(np.random.randint(0, 10**6))
    df = olay_uret(sqrt_s2, mean_pt, n_jet, st.session_state.seed)
    sel = df[df["pT (GeV)"] > pt_cut].nlargest(250, "pT (GeV)")

    with right:
        st.subheader("Parçacık izleri animasyonu (x–y düzlemi)")
        if sel.empty:
            st.warning("pT kesimini düşürün.")
        else:
            N = 40
            th = np.linspace(0, 2 * np.pi, 200)
            fig2 = go.Figure()
            for name, rr in [("İz dedektörü", 1.1), ("EM kalorimetre", 1.8), ("Hadron kalorimetre", 2.9)]:
                fig2.add_scatter(x=rr * np.cos(th), y=rr * np.sin(th), mode="lines",
                                 line=dict(color="gray", dash="dot"), name=name)
            cls = {"yumuşak": ([], [], "#4c9be8"), "orta": ([], [], "#f5a623"), "sert": ([], [], "#e8413c")}
            X, Y = np.zeros((len(sel), N)), np.zeros((len(sel), N))
            for i, r in enumerate(sel.itertuples(index=False)):
                xs, ys = iz(r[0], r[2], r[3], B_det, 2.9)
                key = "sert" if r[0] > 10 else ("orta" if r[0] > 2 else "yumuşak")
                cls[key][0].extend(list(xs) + [None])
                cls[key][1].extend(list(ys) + [None])
                idx = np.linspace(0, len(xs) - 1, N).astype(int)
                X[i], Y[i] = xs[idx], ys[idx]
            for key, (xs, ys, col) in cls.items():
                fig2.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=1.5), opacity=0.4, name=f"{key} iz")
            fig2.add_scatter(x=X[:, -1], y=Y[:, -1], mode="markers", name="Parçacıklar",
                             marker=dict(size=6 + np.minimum(sel["pT (GeV)"].values, 30) / 3,
                                         color=np.log10(sel["pT (GeV)"].values), colorscale="Turbo",
                                         colorbar=dict(title="log₁₀ pT")))
            fig2.add_scatter(x=[0], y=[0], mode="markers", name="Çarpışma noktası",
                             marker=dict(size=10, color="yellow", line=dict(color="black", width=1)))
            fig2.frames = [go.Frame(data=[go.Scatter(x=X[:, k], y=Y[:, k])], traces=[6], name=str(k)) for k in range(N)]
            fig2.update_layout(height=620, xaxis_title="x (m)", yaxis_title="y (m)", margin=dict(b=60))
            fig2.update_yaxes(scaleanchor="x", scaleratio=1)
            add_anim(fig2, [str(k) for k in range(N)], 70)
            st.plotly_chart(fig2, use_container_width=True)
            info("olay")

    st.subheader("Kalorimetre 'lego' grafiği (η–φ)")
    px = (df["pT (GeV)"] * np.cos(df["φ"])).sum()
    py = (df["pT (GeV)"] * np.sin(df["φ"])).sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Parçacık", len(df))
    k2.metric("HT", f"{df['pT (GeV)'].sum():.0f} GeV")
    k3.metric("MET", f"{np.hypot(px, py):.1f} GeV")
    k4.metric("Görünen E / √s", f"{df['E (GeV)'].sum() / (sqrt_s2 * 1000) * 100:.2f} %")
    H, ex, ey = np.histogram2d(df["η"], df["φ"], bins=[20, 24], range=[[-2.5, 2.5], [-np.pi, np.pi]],
                               weights=df["pT (GeV)"])
    mod = st.radio("Görünüm", ["2B ısı haritası", "3B yüzey"], horizontal=True)
    xc, yc = (ex[:-1] + ex[1:]) / 2, (ey[:-1] + ey[1:]) / 2
    if mod.startswith("2B"):
        figl = go.Figure(go.Heatmap(z=H.T, x=xc, y=yc, colorscale="Inferno", colorbar=dict(title="ET (GeV)")))
        figl.update_layout(xaxis_title="η", yaxis_title="φ (rad)", height=420)
    else:
        figl = go.Figure(go.Surface(z=H.T, x=xc, y=yc, colorscale="Inferno"))
        figl.update_layout(scene=dict(xaxis_title="η", yaxis_title="φ", zaxis_title="ET (GeV)"), height=480)
    st.plotly_chart(figl, use_container_width=True)
    info("lego")

    st.subheader("En sert 15 parçacık ve dağılımlar")
    st.dataframe(df.nlargest(15, "pT (GeV)").round(3), use_container_width=True, hide_index=True)
    h1, h2 = st.columns(2)
    h1.plotly_chart(go.Figure(go.Histogram(x=df["pT (GeV)"], nbinsx=40)).update_layout(
        title="pT dağılımı", xaxis_title="pT (GeV)", yaxis_type="log", height=300), use_container_width=True)
    h2.plotly_chart(go.Figure(go.Histogram(x=df["η"], nbinsx=40)).update_layout(
        title="η dağılımı", xaxis_title="η", height=300), use_container_width=True)
    info("tablo2")

with tab3:
    kanal = st.radio("Kanal", ["Z → μ⁺μ⁻", "H → γγ"], horizontal=True)
    if kanal.startswith("Z"):
        m0, gam, lo, hi, tau, sd = 91.1876, 2.4952, 60.0, 120.0, 40.0, 2.0
    else:
        m0, gam, lo, hi, tau, sd = 125.25, 0.0041, 105.0, 160.0, 30.0, 1.7
    c1, c2, c3 = st.columns(3)
    n_sig = c1.slider("Sinyal olayı", 50, 5000, 1000, 50)
    n_bg = c2.slider("Fon olayı", 500, 50_000, 10_000, 500)
    res = c3.slider("Çözünürlük σ (GeV)", 0.5, 5.0, sd, 0.1)

    rng2 = np.random.default_rng(7)
    m_sig = m0 + (gam / 2) * np.tan(np.pi * (rng2.uniform(size=n_sig) - 0.5)) + rng2.normal(0, res, n_sig)
    u = rng2.uniform(size=n_bg)
    a_, b_ = np.exp(-lo / tau), np.exp(-hi / tau)
    m_bg = -tau * np.log(a_ - u * (a_ - b_))
    allm = np.concatenate([m_sig, m_bg])
    lab = np.concatenate([np.ones(n_sig), np.zeros(n_bg)])
    perm = rng2.permutation(len(allm))
    allm, lab = allm[perm], lab[perm]
    bins = np.linspace(lo, hi, 61)
    ctr = (bins[:-1] + bins[1:]) / 2

    def hk(n):
        return np.histogram(allm[:n][lab[:n] == 0], bins)[0], np.histogram(allm[:n][lab[:n] == 1], bins)[0]

    hb, hs = hk(len(allm))
    NF = 25
    figm = go.Figure()
    figm.add_bar(x=ctr, y=hb, name="Fon", marker_color="#4c9be8")
    figm.add_bar(x=ctr, y=hs, name="Sinyal", marker_color="#e8413c")
    figm.frames = [go.Frame(data=[go.Bar(y=hk(int(len(allm) * (k + 1) / NF))[0]),
                                  go.Bar(y=hk(int(len(allm) * (k + 1) / NF))[1])],
                            traces=[0, 1], name=str(k)) for k in range(NF)]
    figm.update_layout(barmode="stack", height=470, xaxis_title="m (GeV)", yaxis_title="Olay / bin",
                       yaxis_range=[0, (hb + hs).max() * 1.2], margin=dict(b=60))
    add_anim(figm, [str(k) for k in range(NF)], 150)
    st.subheader(f"{kanal} — veri biriktikçe tepe belirir")
    st.plotly_chart(figm, use_container_width=True)
    info("kutle")

    w = 2 * max(res, 0.5)
    mask = (ctr > m0 - w) & (ctr < m0 + w)
    S, Bk = int(hs[mask].sum()), int(hb[mask].sum())
    st.subheader("Keşif eğrisi: anlamlılık – veri miktarı")
    fac = np.array([0.1, 0.25, 0.5, 1, 2, 4, 10, 25])
    Z = S * fac / np.sqrt(np.maximum(Bk * fac, 1e-9))
    durum = ["Keşif (≥5σ)" if z >= 5 else ("Kanıt (≥3σ)" if z >= 3 else "Yetersiz") for z in Z]
    figz = go.Figure()
    kk = np.linspace(0.1, 25, 200)
    figz.add_scatter(x=kk, y=S * np.sqrt(kk) / np.sqrt(max(Bk, 1)), name="S/√B", line=dict(width=3))
    figz.add_hline(y=5, line_dash="dash", line_color="red", annotation_text="5σ keşif")
    figz.add_hline(y=3, line_dash="dot", line_color="orange", annotation_text="3σ kanıt")
    figz.update_layout(xaxis_title="Veri çarpanı (×bütünleşik ışıklılık)", yaxis_title="Anlamlılık (σ)", height=350)
    st.plotly_chart(figz, use_container_width=True)
    st.dataframe(pd.DataFrame({"Veri çarpanı": fac, "S": (S * fac).round(0), "B": (Bk * fac).round(0),
                               "S/√B (σ)": Z.round(2), "Durum": durum}), use_container_width=True, hide_index=True)
    st.caption(f"Pencere: m₀ ± {w:.1f} GeV (S={S}, B={Bk}). Sinyal: Breit–Wigner ⊗ Gauss; fon: üstel; oyuncak model.")
    info("kesif")

with tab4:
    sm = pd.DataFrame([
        ("u (yukarı)", "Kuark", 1, "+2/3", "1/2", 0.0022), ("d (aşağı)", "Kuark", 1, "−1/3", "1/2", 0.0047),
        ("c (tılsım)", "Kuark", 2, "+2/3", "1/2", 1.27), ("s (acayip)", "Kuark", 2, "−1/3", "1/2", 0.095),
        ("t (üst)", "Kuark", 3, "+2/3", "1/2", 172.7), ("b (alt)", "Kuark", 3, "−1/3", "1/2", 4.18),
        ("e (elektron)", "Lepton", 1, "−1", "1/2", 0.000511), ("μ (müon)", "Lepton", 2, "−1", "1/2", 0.10566),
        ("τ (tau)", "Lepton", 3, "−1", "1/2", 1.7769),
        ("γ (foton)", "Ayar bozonu", "-", "0", "1", 1e-12), ("g (gluon)", "Ayar bozonu", "-", "0", "1", 1e-12),
        ("W±", "Ayar bozonu", "-", "±1", "1", 80.38), ("Z⁰", "Ayar bozonu", "-", "0", "1", 91.19),
        ("H (Higgs)", "Skaler", "-", "0", "0", 125.25),
    ], columns=["Parçacık", "Tür", "Nesil", "Yük", "Spin", "Kütle (GeV)"])
    st.dataframe(sm, use_container_width=True, hide_index=True)
    colors = {"Kuark": "#e8413c", "Lepton": "#2b7de9", "Ayar bozonu": "#2ca02c", "Skaler": "#9467bd"}
    figs = go.Figure(go.Bar(x=sm["Parçacık"], y=sm["Kütle (GeV)"], marker_color=[colors[t] for t in sm["Tür"]]))
    figs.update_layout(yaxis_type="log", yaxis_title="Kütle (GeV, log)", height=420)
    st.plotly_chart(figs, use_container_width=True)
    st.caption("Foton ve gluon kütlesiz kabul edilir; grafikte log eksen için çok küçük bir değerle gösterilmiştir.")
    info("sm")
