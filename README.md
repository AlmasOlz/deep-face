# deep-face

**deep-face** — фотодағы бетті суретке, бейнеге немесе веб-камерадан келетін тікелей көрініске ауыстырып салатын [Deep-Live-Cam](https://github.com/hacksider/Deep-Live-Cam) жобасының Windows пен NVIDIA видеокарталарына бейімделген нұсқасы.

Бұл жинақта модельдерді тексеріп жүктеу, үш өнімділік режимі және OBS Studio үшін дайын сахна бар. Интерфейсте бастапқы **Deep-Live-Cam** атауы сақталған.

> Өзіңіздің немесе пайдалануға келісім берген адамның суретін қолданыңыз. Өңделген материалды жариялағанда бет ауыстырылғанын көрсетіңіз.

## Авторлар

| Үлес | Автор |
| --- | --- |
| Осы репозиторий мен Windows жинағы | [AlmasOlz](https://github.com/AlmasOlz) |
| Deep-Live-Cam | [hacksider](https://github.com/hacksider) және [жобаға үлес қосқан әзірлеушілер](https://github.com/hacksider/Deep-Live-Cam/graphs/contributors) |
| Негізгі roop коды | [s0md3v](https://github.com/s0md3v/roop) |
| Бетті анықтау және тану | [DeepInsight / InsightFace](https://github.com/deepinsight/insightface) |
| Бетті қалпына келтіру және бейнені өңдеу | [TencentARC / GFPGAN](https://github.com/TencentARC/GFPGAN) және [FFmpeg](https://ffmpeg.org/) |

[Бастапқы жобадағы алғыс пен авторлардың толық тізімі](README_UPSTREAM.md#credits) · [Осы компьютердегі орысша баптау жазбалары](README_RU.md)

## Windows жүйесіне орнату

Төмендегі командаларды PowerShell терезесінде ретімен орындаңыз. Жинақ Python 3.12.10 x64, GTX 1650, PyTorch 2.7.1+cu128 және ONNX Runtime GPU 1.26.0 ортасына негізделген.

### 1. Қажетті бағдарламаларды дайындау

- [Git](https://git-scm.com/downloads/win) және [Python 3.12.10 x64](https://www.python.org/downloads/release/python-31210/) орнатыңыз. Python Launcher компонентін қосыңыз.
- [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) ішінен **Desktop development with C++**, MSVC және Windows SDK компоненттерін таңдаңыз. Олар InsightFace құрастыруға қажет.
- [NVIDIA драйверін](https://www.nvidia.com/Download/index.aspx) жаңартыңыз. Жинақ CUDA 12.8 және cuDNN 9 нұсқаларын қолданады.
- [FFmpeg](https://ffmpeg.org/download.html) архивін ашып, ffmpeg.exe орналасқан bin қалтасын PATH айнымалысына қосыңыз. PowerShell терезесін қайта ашып, тексеріңіз.

~~~powershell
git --version
py -3.12 --version
ffmpeg -version
nvidia-smi
~~~

### 2. Жобаны көшіріп, тәуелділіктерді орнату

~~~powershell
git clone https://github.com/AlmasOlz/deep-face.git
cd deep-face
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install setuptools==80.9.0 wheel Cython==3.0.12 numpy==2.3.5
.\venv\Scripts\python.exe -m pip wheel --no-build-isolation --no-deps insightface==0.7.3 -w downloads/wheels
.\venv\Scripts\python.exe -m pip install --find-links downloads/wheels -r requirements-cuda.lock.txt
.\venv\Scripts\python.exe -m pip check
~~~

Іске қосу скрипттері жобаның түбіріндегі `venv` қалтасын пайдаланады. Орнату сәтті аяқталса, соңғы команда `No broken requirements found.` деп шығарады.

### 3. Модельдерді жүктеу

~~~powershell
.\venv\Scripts\python.exe tools\download_models.py
~~~

Скрипт [Hugging Face қоймасынан](https://huggingface.co/hacksider/deep-live-cam/tree/main) модельдерді жүктейді. Әр файлдың көлемі мен SHA-256 мәнін [тізіммен](downloads/models-metadata.json) салыстырып, нәтижесін `logs/models-verified.json` файлына жазады. Байланыс үзілсе, команданы қайталаңыз. Тексеруден өткен файлдар қайта жүктелмейді.

| Файл немесе қалта | Қызметі |
| --- | --- |
| `models/inswapper_128.onnx` | Бетті ауыстыру |
| `models/insightface/models/buffalo_l/` | Бетті табу және тану |
| `models/gfpgan-1024.onnx` | Бет сапасын жақсарту |

Қосымша өңдеу режимдері мен сүзгілер алғаш қосылғанда интернет қажет болуы мүмкін.

## Іске қосу

~~~powershell
.\start_faceswap.bat
~~~

1. **Select a face** түймесімен бір адамның беті анық көрінетін фотосуретті таңдаңыз.
2. Тікелей көрсету үшін тізімнен физикалық веб-камераны таңдап, **Live** түймесін басыңыз. Нәтиже **Live Preview** терезесінде көрінеді.
3. Сақталған файлды өңдеу үшін **Select a target** арқылы суретті немесе бейнені таңдаңыз. **Start** түймесін басып, нәтижені сақтайтын орынды көрсетіңіз.

Келесі жолы жобаның қалтасынан `start_faceswap.bat` файлын екі рет басу жеткілікті. Скрипт CUDA мен мазмұн сүзгісін қосады.

### Жылдамдық пен сапа

`start_performance.bat` файлын ашып, режим нөмірін таңдаңыз. Кестедегі өлшем бетті өңдеуге қатысты. Бейненің толық ажыратымдылығы бөлек реттеледі.

| Перне | Режим | Бет өлшемі |
| --- | --- | --- |
| 1 | Quality — ең жоғары детализация | 128 × 128 |
| 2 | Balanced — сапа мен жылдамдық теңгерімі | 96 × 96 |
| 3 | Turbo — жылдамдыққа басымдық береді | 64 × 64 |

### OBS виртуалды камерасы

1. [OBS Studio](https://obsproject.com/) орнатып, **Live Preview** терезесін ашыңыз.
2. OBS ішінен **Scene Collection → Import** арқылы [сахна файлын](obs/Deep-Live-Cam.scene.json) импорттаңыз. Импортталған жинақты таңдаңыз.
3. **Window Capture** параметрінен **Live Preview** терезесін таңдаңыз. Көріністі тексеріп, **Start Virtual Camera** түймесін басыңыз.
4. Бейнеқоңырау қолданбасында **OBS Virtual Camera** таңдаңыз. Deep-Live-Cam ішінде физикалық камераны қалдырыңыз.

`start_obs.bat` арқылы автоматты іске қосу үшін OBS стандартты қалтаға орнатылуы және профиль мен сахна жинағының атауы `Deep-Live-Cam` болуы керек.

## Ақауларды шешу

| Белгі | Не істеу керек |
| --- | --- |
| Python табылмады | Жоба қалтасынан 2-қадамды орындап, `venv\Scripts\python.exe` барын тексеріңіз. |
| InsightFace құрастырылмайды | MSVC мен Windows SDK орнатылғанын тексеріп, жаңа терминалда 2-қадамды қайталаңыз. |
| CUDA қатесі | `nvidia-smi` командасын орындап, төмендегі GPU тексерісін іске қосыңыз. |
| Камера ашылмайды | Камераны қолданатын басқа бағдарламаларды жауып, Windows баптауларынан камера рұқсатын тексеріңіз. |
| Көрініс баяу | Бет сапасын жақсартуды өшіріп, Balanced немесе Turbo режимін таңдаңыз. |
| Бағдарлама жабылып қалады | `logs/faceswap-latest.log` файлының соңғы жолдарын қараңыз. |

## Әзірлеушілерге

Негізгі код [modules](modules/) қалтасында, көмекші скрипттер [tools](tools/) қалтасында орналасқан. Модельдерді жүктегеннен кейін CUDA жұмысын тексеріп, автоматты тесттерді іске қосуға болады.

~~~powershell
.\venv\Scripts\python.exe tools\verify_gpu.py
.\venv\Scripts\python.exe -m unittest discover -s tests
~~~

## Лицензия

Бастапқы кодпен бірге [GNU AGPL v3](LICENSE) лицензиясы берілген. Модельдердің пайдалану шарттары бөлек. [InsightFace лицензиясындағы](https://github.com/deepinsight/insightface#license) коммерциялық емес зерттеуге арналған шектеулерді ескеріңіз.
