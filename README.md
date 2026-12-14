# libs-corrections

پایتونِ معادل مراحل پردازش و اصلاح طیف LIBS در Origin: جریان تاریک و پاسخ طیفی، کالیبراسیون طول‌موج، میانگین‌گیری و حذف شات پرت، هموارسازی، خط پایه، فیت Voigt و Deconvolution، خودجذبی، LTE (McWhirter، n_e، بولتزمن، ساها–بولتزمن)، نرمال‌سازی، LOD، PCA و PLS.

## نصب
```bash
pip install -r requirements.txt
```

## اجرا
```bash
python run_pipeline.py my_spectrum.csv --config config.yaml --out outputs
```
فرمت ورودی: CSV که ستون اول طول‌موج (nm) و بقیه ستون‌ها شات‌ها هستند (یک ستون هم کافی است).

خروجی‌ها در `outputs/`: `corrected_spectrum.csv`، `peaks.csv`، `matched_lines.csv`، `report.json`، `spectrum.png`، `boltzmann.png`.

## تست با طیف شبیه‌سازی‌شده
```bash
python examples/make_synthetic.py
python run_pipeline.py examples/synthetic_spectrum.csv
python -m pytest
```

## نکات علمی مهم
- `data/nist_lines.csv` فقط نمونه آموزشی است؛ g، A، E_k را از NIST ASD بگیرید.
- ضرایب Hα (`ne_from_halpha`) و رابطه خودجذبی El Sherbini (`sa_factor_stark`) را با مقاله مرجع خودتان چک کنید.
- پهنای Lorentz فیت Voigt به‌عنوان پهنای اشتارک استفاده می‌شود؛ پهنای دستگاه در بخش Gauss می‌آید.
- اگر شرط McWhirter برقرار نبود، گزارش هشدار می‌دهد (اصلاح آن آزمایشگاهی است: delay/gate).
- اثرات فاز (جامد/مایع/گاز) را نرم‌افزار حل نمی‌کند؛ فقط RSD و میانگین‌گیری آن را نشان می‌دهد.

## ساختار
`libs_corrections/` شامل `preprocess, baseline, peaks, selfabs, plasma, calibration, pipeline`.
