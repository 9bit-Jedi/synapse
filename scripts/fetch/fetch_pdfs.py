"""Fetch ~120 Wikipedia articles as PDF (CC BY-SA). Writes corpus/pdfs/*.pdf and pdfs_meta.jsonl."""
import json, pathlib, requests, time, pypdfium2 as pdfium
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path("data/eval"); OUT = R/"corpus/pdfs"
T = """Photosynthesis,Mitochondrion,DNA,Black_hole,Volcano,Plate_tectonics,Coral_reef,Honey_bee,Octopus,Blue_whale,Penguin,Giant_panda,Amazon_rainforest,Sahara,Mount_Everest,Great_Barrier_Reef,Nile,Antarctica,Aurora,Tornado,Hurricane,Glacier,Tsunami,Earthquake,Solar_System,Mars,Jupiter,Saturn,Moon,Apollo_11,International_Space_Station,Hubble_Space_Telescope,Telescope,Microscope,Printing_press,Steam_engine,Bicycle,Airplane,Submarine,Railway,Internet,Transistor,Laser,Battery_(electricity),Wind_turbine,Solar_panel,Nuclear_power,Hydroelectricity,Penicillin,Vaccine,Human_heart,Human_brain,Immune_system,Insulin,Malaria,Tuberculosis,Sleep,Coffee,Tea,Chocolate,Bread,Rice,Wheat,Potato,Tomato,Olive,Honey,Sushi,Pizza,Great_Wall_of_China,Pyramids_of_Giza,Colosseum,Taj_Mahal,Machu_Picchu,Stonehenge,Eiffel_Tower,Statue_of_Liberty,Leonardo_da_Vinci,Isaac_Newton,Albert_Einstein,Marie_Curie,Charles_Darwin,Galileo_Galilei,Nikola_Tesla,Ada_Lovelace,Alan_Turing,Mahatma_Gandhi,Roman_Empire,Ancient_Egypt,Ancient_Greece,Silk_Road,Renaissance,Industrial_Revolution,French_Revolution,Viking_Age,Mongol_Empire,Maya_civilization,Piano,Violin,Guitar,Jazz,Opera,Chess,Football,Cricket,Olympic_Games,Tennis,Basketball,Origami,Photography,Cinema,Mona_Lisa,Impressionism,Shakespeare,Mathematics,Prime_number,Pi,Algebra,Probability,Periodic_table,Gravity,Electricity,Magnetism,Light,Sound,Climate_change,Ocean,River,Desert""".split(",")
H = {"User-Agent": "eval-corpus-builder/0.1"}
def dl(t):
    p = OUT/f"{t}.pdf"
    if not p.exists():
        for k in range(4):
            r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/pdf/{t}", headers=H, timeout=120)
            if r.ok and r.content[:4] == b"%PDF": p.write_bytes(r.content); return t
            time.sleep(2+3*k)
        return None
    return t
with ThreadPoolExecutor(2) as ex: ok = [t for t in ex.map(dl, T) if t]
res, err = [], []  # pdfium is not thread-safe: parse serially
for t in ok:
    p = OUT/f"{t}.pdf"
    try:
        d = pdfium.PdfDocument(p); n = len(d); chars = sum(len(d[i].get_textpage().get_text_range()) for i in range(n)); d.close()
        res.append({"record_id": f"pdf:{t}", "file": f"corpus/pdfs/{t}.pdf", "title": t.replace("_"," "), "pages": n, "chars": chars})
    except Exception as e: err.append({"file": str(p), "error": str(e)})
with open(R/"pdfs_meta.jsonl","w") as f:
    for x in res: f.write(json.dumps(x)+"\n")
with open(R/"pdf_errors.jsonl","w") as f:
    for x in err: f.write(json.dumps(x)+"\n")
print(len(res),"ok,",len(err),"errors of",len(T),"| min chars",min(x["chars"] for x in res),"| pages",sum(x["pages"] for x in res))
