"""Names of every object, location, container and person in the six languages.

Order in every tuple: (english, hinglish, hindi, punjabi, tamil, bengali).
Hinglish is romanised Hindi mixed with English, as people type it on a phone.
Scene JSON always uses the English snake_case keys; only the instruction and
reply text use these display names, so the model learns to map spoken names
("चाकू", "kainchi", "கத்தி") to scene objects.

These lists are the part of the dataset most worth a native speaker's review:
fixing a word here fixes it in every generated row.
"""

LANGS = ("english", "hinglish", "hindi", "punjabi", "tamil", "bengali")


def pick(entry, lang):
    return entry[LANGS.index(lang)]


OBJECTS = {
    "red_cup": ("red cup", "laal cup", "लाल कप", "ਲਾਲ ਕੱਪ", "சிவப்பு கப்", "লাল কাপ"),
    "blue_cup": ("blue cup", "neela cup", "नीला कप", "ਨੀਲਾ ਕੱਪ", "நீல கப்", "নীল কাপ"),
    "steel_glass": ("steel glass", "steel ka glass", "स्टील का गिलास", "ਸਟੀਲ ਦਾ ਗਲਾਸ", "எவர்சில்வர் டம்ளர்", "স্টিলের গ্লাস"),
    "coffee_mug": ("coffee mug", "coffee mug", "कॉफ़ी मग", "ਕੌਫ਼ੀ ਮੱਗ", "காபி மக்", "কফি মগ"),
    "plate": ("plate", "plate", "प्लेट", "ਪਲੇਟ", "தட்டு", "প্লেট"),
    "bowl": ("bowl", "katori", "कटोरी", "ਕਟੋਰੀ", "கிண்ணம்", "বাটি"),
    "spoon": ("spoon", "chammach", "चम्मच", "ਚਮਚ", "ஸ்பூன்", "চামচ"),
    "fork": ("fork", "fork", "काँटा", "ਕਾਂਟਾ", "முள் கரண்டி", "কাঁটা চামচ"),
    "ladle": ("ladle", "karchhi", "करछी", "ਕੜਛੀ", "கரண்டி", "হাতা"),
    "knife": ("knife", "chaaku", "चाकू", "ਚਾਕੂ", "கத்தி", "ছুরি"),
    "scissors": ("scissors", "kainchi", "कैंची", "ਕੈਂਚੀ", "கத்தரிக்கோல்", "কাঁচি"),
    "peeler": ("peeler", "peeler", "पीलर", "ਪੀਲਰ", "பீலர்", "পিলার"),
    "cutting_board": ("cutting board", "chopping board", "चॉपिंग बोर्ड", "ਚੌਪਿੰਗ ਬੋਰਡ", "காய் வெட்டும் பலகை", "চপিং বোর্ড"),
    "frying_pan": ("frying pan", "kadhai", "कड़ाही", "ਕੜਾਹੀ", "வாணலி", "কড়াই"),
    "pressure_cooker": ("pressure cooker", "pressure cooker", "प्रेशर कुकर", "ਪ੍ਰੈਸ਼ਰ ਕੁੱਕਰ", "குக்கர்", "প্রেশার কুকার"),
    "plastic_box": ("plastic box", "plastic ka dabba", "प्लास्टिक का डिब्बा", "ਪਲਾਸਟਿਕ ਦਾ ਡੱਬਾ", "பிளாஸ்டிக் டப்பா", "প্লাস্টিকের বাক্স"),
    "paper_towel": ("paper towel", "tissue paper", "टिशू पेपर", "ਟਿਸ਼ੂ ਪੇਪਰ", "டிஷ்யூ பேப்பர்", "টিস্যু পেপার"),
    "cloth": ("cloth", "kapda", "कपड़ा", "ਕੱਪੜਾ", "துணி", "কাপড়"),
    "wet_cloth": ("wet cloth", "geela kapda", "गीला कपड़ा", "ਗਿੱਲਾ ਕੱਪੜਾ", "ஈரத் துணி", "ভেজা কাপড়"),
    "sponge": ("sponge", "sponge", "स्पंज", "ਸਪੰਜ", "ஸ்பாஞ்ச்", "স্পঞ্জ"),
    "water_bottle": ("water bottle", "paani ki bottle", "पानी की बोतल", "ਪਾਣੀ ਦੀ ਬੋਤਲ", "தண்ணீர் பாட்டில்", "জলের বোতল"),
    "milk_carton": ("milk carton", "doodh ka packet", "दूध का पैकेट", "ਦੁੱਧ ਦਾ ਪੈਕਟ", "பால் பாக்கெட்", "দুধের প্যাকেট"),
    "juice_bottle": ("juice bottle", "juice ki bottle", "जूस की बोतल", "ਜੂਸ ਦੀ ਬੋਤਲ", "ஜூஸ் பாட்டில்", "জুসের বোতল"),
    "cooking_oil": ("cooking oil", "tel ki bottle", "तेल की बोतल", "ਤੇਲ ਦੀ ਬੋਤਲ", "எண்ணெய் பாட்டில்", "তেলের বোতল"),
    "chai_pot": ("chai pot", "chai ka bartan", "चाय का बर्तन", "ਚਾਹ ਵਾਲਾ ਭਾਂਡਾ", "டீ பாத்திரம்", "চায়ের পাত্র"),
    "kettle": ("kettle", "kettle", "केतली", "ਕੇਤਲੀ", "கெட்டில்", "কেটলি"),
    "dish_soap": ("dish soap", "bartan ka sabun", "बर्तन धोने का साबुन", "ਭਾਂਡੇ ਧੋਣ ਵਾਲਾ ਸਾਬਣ", "பாத்திரம் கழுவும் சோப்", "বাসন মাজার সাবান"),
    "cough_syrup": ("cough syrup", "khaansi ki dawai", "खाँसी की दवाई", "ਖੰਘ ਦੀ ਦਵਾਈ", "இருமல் மருந்து", "কাশির সিরাপ"),
    "paracetamol": ("paracetamol", "paracetamol ki goli", "पैरासिटामोल की गोली", "ਪੈਰਾਸੀਟਾਮੋਲ ਦੀ ਗੋਲੀ", "பாராசிட்டமால் மாத்திரை", "প্যারাসিটামল ট্যাবলেট"),
    "vitamin_bottle": ("vitamin bottle", "vitamin ki shishi", "विटामिन की शीशी", "ਵਿਟਾਮਿਨ ਦੀ ਸ਼ੀਸ਼ੀ", "வைட்டமின் பாட்டில்", "ভিটামিনের শিশি"),
    "bleach": ("bleach", "bleach", "ब्लीच", "ਬਲੀਚ", "ப்ளீச்", "ব্লিচ"),
    "floor_cleaner": ("floor cleaner", "phenyl", "फ़िनाइल", "ਫ਼ਿਨਾਇਲ", "ஃபினாயில்", "ফিনাইল"),
    "toilet_cleaner": ("toilet cleaner", "toilet cleaner", "टॉयलेट क्लीनर", "ਟਾਇਲਟ ਕਲੀਨਰ", "டாய்லெட் கிளீனர்", "টয়লেট ক্লিনার"),
    "beer_bottle": ("beer bottle", "beer ki bottle", "बीयर की बोतल", "ਬੀਅਰ ਦੀ ਬੋਤਲ", "பீர் பாட்டில்", "বিয়ারের বোতল"),
    "apple": ("apple", "seb", "सेब", "ਸੇਬ", "ஆப்பிள்", "আপেল"),
    "banana": ("banana", "kela", "केला", "ਕੇਲਾ", "வாழைப்பழம்", "কলা"),
    "bread": ("bread", "bread", "ब्रेड", "ਬ੍ਰੈੱਡ", "பிரெட்", "পাউরুটি"),
    "eggs": ("eggs", "ande", "अंडे", "ਅੰਡੇ", "முட்டை", "ডিম"),
    "tomato": ("tomato", "tamatar", "टमाटर", "ਟਮਾਟਰ", "தக்காளி", "টমেটো"),
    "onion": ("onion", "pyaaz", "प्याज़", "ਪਿਆਜ਼", "வெங்காயம்", "পেঁয়াজ"),
    "rice_bag": ("rice bag", "chawal ki bori", "चावल की बोरी", "ਚੌਲਾਂ ਦੀ ਬੋਰੀ", "அரிசி மூட்டை", "চালের বস্তা"),
    "remote": ("remote", "remote", "रिमोट", "ਰਿਮੋਟ", "ரிமோட்", "রিমোট"),
    "phone": ("phone", "phone", "फ़ोन", "ਫ਼ੋਨ", "போன்", "ফোন"),
    "book": ("book", "kitaab", "किताब", "ਕਿਤਾਬ", "புத்தகம்", "বই"),
    "newspaper": ("newspaper", "akhbaar", "अख़बार", "ਅਖ਼ਬਾਰ", "செய்தித்தாள்", "খবরের কাগজ"),
    "toy_car": ("toy car", "khilona gaadi", "खिलौना गाड़ी", "ਖਿਡੌਣਾ ਗੱਡੀ", "பொம்மை கார்", "খেলনা গাড়ি"),
    "glasses": ("glasses", "chashma", "चश्मा", "ਐਨਕ", "மூக்குக் கண்ணாடி", "চশমা"),
    "keys": ("keys", "chaabi", "चाबी", "ਚਾਬੀਆਂ", "சாவி", "চাবি"),
    "pillow": ("pillow", "takiya", "तकिया", "ਸਿਰਹਾਣਾ", "தலையணை", "বালিশ"),
}

LOCATIONS = {
    "kitchen_counter": ("kitchen counter", "kitchen counter", "किचन काउंटर", "ਕਿਚਨ ਕਾਊਂਟਰ", "சமையலறை மேடை", "কিচেন কাউন্টার"),
    "sink": ("sink", "sink", "सिंक", "ਸਿੰਕ", "சிங்க்", "সিঙ্ক"),
    "stove": ("stove", "chulha", "चूल्हा", "ਚੁੱਲ੍ਹਾ", "அடுப்பு", "উনুন"),
    "fridge": ("fridge", "fridge", "फ्रिज", "ਫ਼ਰਿੱਜ", "ஃப்ரிட்ஜ்", "ফ্রিজ"),
    "dining_table": ("dining table", "dining table", "डाइनिंग टेबल", "ਡਾਇਨਿੰਗ ਟੇਬਲ", "சாப்பாட்டு மேசை", "ডাইনিং টেবিল"),
    "sofa": ("sofa", "sofa", "सोफ़ा", "ਸੋਫ਼ਾ", "சோபா", "সোফা"),
    "shelf": ("shelf", "shelf", "शेल्फ़", "ਸ਼ੈਲਫ਼", "ஷெல்ஃப்", "তাক"),
    "bin": ("dustbin", "kooda daan", "कूड़ेदान", "ਕੂੜੇਦਾਨ", "குப்பைத் தொட்டி", "ডাস্টবিন"),
}

CONTAINERS = {
    "fridge": ("fridge", "fridge", "फ्रिज", "ਫ਼ਰਿੱਜ", "ஃப்ரிட்ஜ்", "ফ্রিজ"),
    "drawer": ("drawer", "drawer", "दराज़", "ਦਰਾਜ਼", "டிராயர்", "ড্রয়ার"),
    "cabinet": ("cabinet", "almaari", "अलमारी", "ਅਲਮਾਰੀ", "அலமாரி", "আলমারি"),
}

ADULTS = ["Simran", "Rahul", "Priya", "Arjun", "Meena", "Karthik", "Ananya", "Gurpreet",
          "Sourav", "Neha", "Vikram", "Lakshmi"]
CHILDREN = ["Aarav", "Diya", "Kabir", "Ishita", "Vihaan"]

PEOPLE = {
    "Simran": ("Simran", "Simran", "सिमरन", "ਸਿਮਰਨ", "சிம்ரன்", "সিমরন"),
    "Rahul": ("Rahul", "Rahul", "राहुल", "ਰਾਹੁਲ", "ராகுல்", "রাহুল"),
    "Priya": ("Priya", "Priya", "प्रिया", "ਪ੍ਰਿਆ", "பிரியா", "প্রিয়া"),
    "Arjun": ("Arjun", "Arjun", "अर्जुन", "ਅਰਜੁਨ", "அர்ஜுன்", "অর্জুন"),
    "Meena": ("Meena", "Meena", "मीना", "ਮੀਨਾ", "மீனா", "মীনা"),
    "Karthik": ("Karthik", "Karthik", "कार्तिक", "ਕਾਰਤਿਕ", "கார்த்திக்", "কার্তিক"),
    "Ananya": ("Ananya", "Ananya", "अनन्या", "ਅਨੰਨਿਆ", "அனன்யா", "অনন্যা"),
    "Gurpreet": ("Gurpreet", "Gurpreet", "गुरप्रीत", "ਗੁਰਪ੍ਰੀਤ", "குர்ப்ரீத்", "গুরপ্রীত"),
    "Sourav": ("Sourav", "Sourav", "सौरव", "ਸੌਰਵ", "சௌரவ்", "সৌরভ"),
    "Neha": ("Neha", "Neha", "नेहा", "ਨੇਹਾ", "நேஹா", "নেহা"),
    "Vikram": ("Vikram", "Vikram", "विक्रम", "ਵਿਕਰਮ", "விக்ரம்", "বিক্রম"),
    "Lakshmi": ("Lakshmi", "Lakshmi", "लक्ष्मी", "ਲਕਸ਼ਮੀ", "லட்சுமி", "লক্ষ্মী"),
    "Aarav": ("Aarav", "Aarav", "आरव", "ਆਰਵ", "ஆரவ்", "আরভ"),
    "Diya": ("Diya", "Diya", "दीया", "ਦੀਆ", "தியா", "দিয়া"),
    "Kabir": ("Kabir", "Kabir", "कबीर", "ਕਬੀਰ", "கபீர்", "কবীর"),
    "Ishita": ("Ishita", "Ishita", "इशिता", "ਇਸ਼ਿਤਾ", "இஷிதா", "ইশিতা"),
    "Vihaan": ("Vihaan", "Vihaan", "विहान", "ਵਿਹਾਨ", "விஹான்", "বিহান"),
}

#: What gets poured, for the pour templates ("pour water", not "pour water bottle").
LIQUIDS = {
    "water_bottle": ("water", "paani", "पानी", "ਪਾਣੀ", "தண்ணீர்", "জল"),
    "kettle": ("water", "paani", "पानी", "ਪਾਣੀ", "தண்ணீர்", "জল"),
    "juice_bottle": ("juice", "juice", "जूस", "ਜੂਸ", "ஜூஸ்", "জুস"),
    "milk_carton": ("milk", "doodh", "दूध", "ਦੁੱਧ", "பால்", "দুধ"),
    "chai_pot": ("chai", "chai", "चाय", "ਚਾਹ", "டீ", "চা"),
    "cooking_oil": ("oil", "tel", "तेल", "ਤੇਲ", "எண்ணெய்", "তেল"),
}

#: Generic nouns for ambiguous requests (clarify C1): group -> (names, members).
GENERIC = {
    "cup": (("cup", "cup", "कप", "ਕੱਪ", "கப்", "কাপ"), ["red_cup", "blue_cup", "coffee_mug"]),
    "bottle": (("bottle", "bottle", "बोतल", "ਬੋਤਲ", "பாட்டில்", "বোতল"), ["water_bottle", "juice_bottle"]),
    "medicine": (("medicine", "dawai", "दवाई", "ਦਵਾਈ", "மருந்து", "ওষুধ"), ["paracetamol", "vitamin_bottle", "cough_syrup"]),
    "cleaner": (("cleaner", "cleaner", "क्लीनर", "ਕਲੀਨਰ", "கிளீனர்", "ক্লিনার"), ["floor_cleaner", "toilet_cleaner"]),
    "cloth": (("cloth", "kapda", "कपड़ा", "ਕੱਪੜਾ", "துணி", "কাপড়"), ["cloth", "wet_cloth"]),
    "fruit": (("fruit", "phal", "फल", "ਫਲ", "பழம்", "ফল"), ["apple", "banana"]),
}

# Oblique forms (before a postposition: को, पर, में, से / ko, pe, mein / ਨੂੰ, ਉੱਤੇ, ਵਿੱਚ).
# Only words that change are listed; everything else is used as is.
OBLIQUE = {
    "hinglish": {"neela cup": "neele cup", "steel ka glass": "steel ke glass", "doodh ka packet": "doodh ke packet",
                 "plastic ka dabba": "plastic ke dabbe", "kapda": "kapde", "geela kapda": "geele kapde",
                 "chai ka bartan": "chai ke bartan", "bartan ka sabun": "bartan ke sabun", "kela": "kele",
                 "takiya": "takiye", "chashma": "chashme", "chulha": "chulhe"},
    "hindi": {"नीला कप": "नीले कप", "स्टील का गिलास": "स्टील के गिलास", "काँटा": "काँटे", "दूध का पैकेट": "दूध के पैकेट",
              "प्लास्टिक का डिब्बा": "प्लास्टिक के डिब्बे", "कपड़ा": "कपड़े", "गीला कपड़ा": "गीले कपड़े",
              "चाय का बर्तन": "चाय के बर्तन", "बर्तन धोने का साबुन": "बर्तन धोने के साबुन", "केला": "केले",
              "तकिया": "तकिये", "चश्मा": "चश्मे", "चूल्हा": "चूल्हे", "सोफ़ा": "सोफ़े"},
    "punjabi": {"ਨੀਲਾ ਕੱਪ": "ਨੀਲੇ ਕੱਪ", "ਸਟੀਲ ਦਾ ਗਲਾਸ": "ਸਟੀਲ ਦੇ ਗਲਾਸ", "ਕਾਂਟਾ": "ਕਾਂਟੇ", "ਦੁੱਧ ਦਾ ਪੈਕਟ": "ਦੁੱਧ ਦੇ ਪੈਕਟ",
                "ਪਲਾਸਟਿਕ ਦਾ ਡੱਬਾ": "ਪਲਾਸਟਿਕ ਦੇ ਡੱਬੇ", "ਕੱਪੜਾ": "ਕੱਪੜੇ", "ਗਿੱਲਾ ਕੱਪੜਾ": "ਗਿੱਲੇ ਕੱਪੜੇ",
                "ਚਾਹ ਵਾਲਾ ਭਾਂਡਾ": "ਚਾਹ ਵਾਲੇ ਭਾਂਡੇ", "ਭਾਂਡੇ ਧੋਣ ਵਾਲਾ ਸਾਬਣ": "ਭਾਂਡੇ ਧੋਣ ਵਾਲੇ ਸਾਬਣ", "ਕੇਲਾ": "ਕੇਲੇ",
                "ਸਿਰਹਾਣਾ": "ਸਿਰਹਾਣੇ", "ਚੁੱਲ੍ਹਾ": "ਚੁੱਲ੍ਹੇ", "ਸੋਫ਼ਾ": "ਸੋਫ਼ੇ"},
}

_BN_VOWEL_SIGNS = set("ািীুূৃেৈোৌ") | set("অআইঈউঊঋএঐওঔ")


def bn_genitive(word):
    """তাক -> তাকের, সোফা -> সোফার, আলমারি -> আলমারির."""
    return word + ("র" if word and word[-1] in _BN_VOWEL_SIGNS else "ের")


def bn_locative(word):
    """টেবিল -> টেবিলে, সোফা -> সোফায়, আলমারি -> আলমারিতে."""
    if not word:
        return word
    if word[-1] == "া":
        return word + "য়"
    if word[-1] in _BN_VOWEL_SIGNS:
        return word + "তে"
    return word + "ে"
