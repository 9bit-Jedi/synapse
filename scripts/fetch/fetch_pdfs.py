"""Fetch 1,000 Wikipedia articles as PDF (CC BY-SA). Writes corpus/pdfs/*.pdf, pdfs_meta.jsonl and pdf_errors.jsonl."""
import json
import random
import time
import pathlib
import requests
import pypdfium2 as pdfium
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = "data/eval/"
PDF_COUNT = 1000
DOWNLOAD_THREADS = 2
MAX_ATTEMPTS = 6
HEADERS = {"User-Agent": "eval-corpus-builder/0.1"}
API_URL = "https://en.wikipedia.org/w/api.php"
# the 120 articles of the first (small) corpus, kept so the cross-modal queries still have their pages
SEED_TITLES = """Photosynthesis,Mitochondrion,DNA,Black_hole,Volcano,Plate_tectonics,Coral_reef,Honey_bee,Octopus,Blue_whale,Penguin,Giant_panda,Amazon_rainforest,Sahara,Mount_Everest,Great_Barrier_Reef,Nile,Antarctica,Aurora,Tornado,Hurricane,Glacier,Tsunami,Earthquake,Solar_System,Mars,Jupiter,Saturn,Moon,Apollo_11,International_Space_Station,Hubble_Space_Telescope,Telescope,Microscope,Printing_press,Steam_engine,Bicycle,Airplane,Submarine,Railway,Internet,Transistor,Laser,Battery_(electricity),Wind_turbine,Solar_panel,Nuclear_power,Hydroelectricity,Penicillin,Vaccine,Human_heart,Human_brain,Immune_system,Insulin,Malaria,Tuberculosis,Sleep,Coffee,Tea,Chocolate,Bread,Rice,Wheat,Potato,Tomato,Olive,Honey,Sushi,Pizza,Great_Wall_of_China,Pyramids_of_Giza,Colosseum,Taj_Mahal,Machu_Picchu,Stonehenge,Eiffel_Tower,Statue_of_Liberty,Leonardo_da_Vinci,Isaac_Newton,Albert_Einstein,Marie_Curie,Charles_Darwin,Galileo_Galilei,Nikola_Tesla,Ada_Lovelace,Alan_Turing,Mahatma_Gandhi,Roman_Empire,Ancient_Egypt,Ancient_Greece,Silk_Road,Renaissance,Industrial_Revolution,French_Revolution,Viking_Age,Mongol_Empire,Maya_civilization,Piano,Violin,Guitar,Jazz,Opera,Chess,Football,Cricket,Olympic_Games,Tennis,Basketball,Origami,Photography,Cinema,Mona_Lisa,Impressionism,Shakespeare,Mathematics,Prime_number,Pi,Algebra,Probability,Periodic_table,Gravity,Electricity,Magnetism,Light,Sound,Climate_change,Ocean,River,Desert""".split(",")

# the rest come from Wikipedia's "vital articles, level 3" list (999 articles), shuffled
response = requests.get(API_URL, headers=HEADERS, params=dict(
    action="parse", page="Wikipedia:Vital articles/Level/3", prop="links", format="json", redirects=1))
vital_titles = []
for link in response.json()["parse"]["links"]:
    if link["ns"] == 0 and "missing" not in link:
        vital_titles.append(link["*"].replace(" ", "_"))
random.seed(0)
random.shuffle(vital_titles)
titles = list(dict.fromkeys(SEED_TITLES + vital_titles))[:PDF_COUNT]

pdfs_dir = pathlib.Path(DATA_DIR + "corpus/pdfs")
pdfs_dir.mkdir(parents=True, exist_ok=True)


def download(title):
    # "/" in a title cannot be a file name
    pdf_path = pdfs_dir / (title.replace("/", "_") + ".pdf")
    if pdf_path.exists():
        return title
    for attempt in range(MAX_ATTEMPTS):
        response = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/pdf/{title}", headers=HEADERS, timeout=120)
        if response.ok and response.content[:4] == b"%PDF":
            pdf_path.write_bytes(response.content)
            return title
        time.sleep(5 * 2 ** attempt)
    return None


with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
    downloaded = [title for title in pool.map(download, titles) if title]

# pdfium is not thread-safe, so parse serially
meta_rows = []
error_rows = []
for title in downloaded:
    pdf_path = pdfs_dir / (title.replace("/", "_") + ".pdf")
    try:
        document = pdfium.PdfDocument(pdf_path)
        page_count = len(document)
        characters = sum(len(document[i].get_textpage().get_text_range()) for i in range(page_count))
        document.close()
        meta_rows.append({"record_id": f"pdf:{pdf_path.stem}", "file": f"corpus/pdfs/{pdf_path.name}",
                          "title": title.replace("_", " "), "pages": page_count, "chars": characters})
    except Exception as error:
        error_rows.append({"file": str(pdf_path), "error": str(error)})

with open(DATA_DIR + "pdfs_meta.jsonl", "w") as meta_file:
    for row in meta_rows:
        meta_file.write(json.dumps(row) + "\n")
with open(DATA_DIR + "pdf_errors.jsonl", "w") as error_file:
    for row in error_rows:
        error_file.write(json.dumps(row) + "\n")
print(len(meta_rows), "ok,", len(error_rows), "errors of", len(titles), "| pages", sum(row["pages"] for row in meta_rows))
