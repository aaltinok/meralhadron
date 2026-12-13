# MERAL Laboratuvarı

Kurulum:

    pip install -r requirements.txt

Çalıştırma:

    streamlit run MERAL_Lab.py

Sol menüde iki sayfa vardır: MERAL Simülasyon Laboratuvarı ve MERAL Senaryo Laboratuvarı.

Dosyalar:

- MERAL_Lab.py: giriş dosyası ve sayfa menüsü
- sayfa_simulasyon.py: hızlandırıcı, çarpışma, değişmez kütle ve Standart Model sayfası
- sayfa_senaryo.py: senaryo laboratuvarı (12 sekme)
- fizik.py: fizik ve istatistik fonksiyonları
- metinler.py: açıklama metinleri

Olay üretimi basitleştirilmiş Monte Carlo modelidir; tesir kesitleri büyüklük mertebesindedir.
İsteğe bağlı: pythia8mc (gerçek Pythia8 olayları), uproot (ROOT dosyası okuma).
