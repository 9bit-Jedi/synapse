import json, re
D = "data/eval/"; Q = [json.loads(l) for l in open(D+"queries_v0_verbatim.jsonl")]
P = {"q040": "Is there evidence of interbreeding between blue whale ancestors and other whale species?",
"q041": "How is the wavelength of light related to its frequency?",
"q042": "Why isn't the number one counted as a prime number?",
"q044": "What makes laser light different from ordinary light bulbs?",
"q045": "What are the small spots on a potato skin and what do they do?",
"q046": "What celebration took place when the Statue of Liberty was finished?",
"q049": "How do researchers measure brain activity and breathing while people sleep in a lab?",
"q052": "Which holiday in India marks Gandhi's birth, and what is it called internationally?",
"q054": "How can visitors get up to the upper levels of the Eiffel Tower?",
"q055": "Where does the word coffee come from?",
"q056": "How does the way a microscope lights its sample improve contrast and resolution?",
"q059": "Which compartment lies between the outer and inner membranes of a mitochondrion?",
"q060": "Why is the giant panda's Chinese name similar to the red panda's name?",
"q062": "How does the body defend itself against infection?",
"q063": "Did the Maya perform human sacrifice as part of their religion?",
"q066": "How do plants split water to make oxygen during photosynthesis?",
"q067": "What are some visible effects of global warming on coral and wildfires?",
"q070": "Why is the Hubble telescope considered important for science and public interest?",
"q071": "What technologies are still used instead of transistors at very high frequencies or voltages?",
"q072": "How big can an octopus get in weight and arm span?",
"q073": "What region of the Milky Way contains the Solar System?",
"q075": "Where does the word lunar come from?",
"q076": "What links the space station's solar panels and radiators to its pressurized modules?",
"q077": "Why can the word aurora be used as an uncountable noun?"}
for q in Q: q["query"] = P.get(q["qid"], q["query"])
M = [json.loads(l) for l in open(D+"images_meta.jsonl")]
T = [("Pizza", "pizza", "a pizza"), ("Bicycle", "bicycle|bike", "riding a bicycle"), ("Railway", "train", "a train on railway tracks"),
("Airplane", "airplane|plane|jet", "an airplane"), ("Football", "soccer|football", "playing football"), ("Coffee", "coffee", "a cup of coffee"),
("Tea", r"\btea\b", "a cup of tea"), ("Photography", "camera", "taking photographs with a camera"), ("Tomato", "tomato", "tomatoes"),
("Chocolate", "chocolate", "chocolate"), ("Ocean", "ocean", "the ocean"), ("River", "river", "a river"), ("Guitar", "guitar", "playing a guitar")]
for t, k, q in T:
    ims = [m["record_id"] for m in M if re.search(k if k.startswith("\\") else r"\b(" + k + r")s?\b", " ".join(m["captions"]).lower())]
    Q.append(dict(qid=f"q{len(Q):03d}", query=q, relevant_ids=[f"pdf:{t}"] + ims, gt_modality="image,pdf"))
with open(D+"queries.jsonl", "w") as f:
    for q in Q: f.write(json.dumps(q)+"\n")
print(len(Q), [(q["query"], len(q["relevant_ids"])) for q in Q[78:]])
