"""Domain dictionaries used by preprocessing and feature engineering.

* MEDICATION_SYNONYMS  – brand / misspelling -> generic name (pharmaceutical dictionary)
* MEDICATION_CATEGORY  – generic name -> category (antidepressant / antipsychotic / mood stabilizer / anxiolytic / stimulant)
* DOMAIN_POSITIVE / DOMAIN_NEGATIVE – mental-health specific sentiment cues that general lexica (VADER, TextBlob) miss

The lists are deliberately compact and easy to extend.
"""

MEDICATION_CATEGORY = {
    # SSRIs / SNRIs / atypical antidepressants
    "sertraline": "antidepressant", "fluoxetine": "antidepressant", "escitalopram": "antidepressant",
    "citalopram": "antidepressant", "paroxetine": "antidepressant", "fluvoxamine": "antidepressant",
    "venlafaxine": "antidepressant", "desvenlafaxine": "antidepressant", "duloxetine": "antidepressant",
    "bupropion": "antidepressant", "mirtazapine": "antidepressant", "trazodone": "antidepressant",
    "vortioxetine": "antidepressant", "vilazodone": "antidepressant", "amitriptyline": "antidepressant",
    "nortriptyline": "antidepressant", "levomilnacipran": "antidepressant",
    # antipsychotics
    "aripiprazole": "antipsychotic", "quetiapine": "antipsychotic", "olanzapine": "antipsychotic",
    "risperidone": "antipsychotic", "lurasidone": "antipsychotic", "ziprasidone": "antipsychotic",
    "brexpiprazole": "antipsychotic", "cariprazine": "antipsychotic", "haloperidol": "antipsychotic",
    "clozapine": "antipsychotic", "paliperidone": "antipsychotic",
    # mood stabilisers
    "lithium": "mood_stabilizer", "lamotrigine": "mood_stabilizer", "valproate": "mood_stabilizer",
    "carbamazepine": "mood_stabilizer", "oxcarbazepine": "mood_stabilizer", "topiramate": "mood_stabilizer",
    # anxiolytics / hypnotics
    "alprazolam": "anxiolytic", "clonazepam": "anxiolytic", "lorazepam": "anxiolytic",
    "diazepam": "anxiolytic", "buspirone": "anxiolytic", "hydroxyzine": "anxiolytic",
    "zolpidem": "anxiolytic", "propranolol": "anxiolytic", "gabapentin": "anxiolytic",
    # stimulants / ADHD
    "methylphenidate": "stimulant", "amphetamine": "stimulant", "lisdexamfetamine": "stimulant",
    "atomoxetine": "stimulant", "guanfacine": "stimulant",
}

MEDICATION_SYNONYMS = {
    "zoloft": "sertraline", "prozac": "fluoxetine", "sarafem": "fluoxetine", "lexapro": "escitalopram",
    "cipralex": "escitalopram", "celexa": "citalopram", "paxil": "paroxetine", "paxil cr": "paroxetine",
    "luvox": "fluvoxamine", "effexor": "venlafaxine", "effexor xr": "venlafaxine", "pristiq": "desvenlafaxine",
    "cymbalta": "duloxetine", "wellbutrin": "bupropion", "wellbutrin xl": "bupropion", "wellbutrin sr": "bupropion",
    "zyban": "bupropion", "remeron": "mirtazapine", "desyrel": "trazodone", "trintellix": "vortioxetine",
    "brintellix": "vortioxetine", "viibryd": "vilazodone", "elavil": "amitriptyline", "pamelor": "nortriptyline",
    "fetzima": "levomilnacipran",
    "abilify": "aripiprazole", "seroquel": "quetiapine", "seroquel xr": "quetiapine", "zyprexa": "olanzapine",
    "risperdal": "risperidone", "latuda": "lurasidone", "geodon": "ziprasidone", "rexulti": "brexpiprazole",
    "vraylar": "cariprazine", "haldol": "haloperidol", "clozaril": "clozapine", "invega": "paliperidone",
    "lithobid": "lithium", "lamictal": "lamotrigine", "depakote": "valproate", "divalproex": "valproate",
    "valproic acid": "valproate", "tegretol": "carbamazepine", "trileptal": "oxcarbazepine", "topamax": "topiramate",
    "xanax": "alprazolam", "klonopin": "clonazepam", "ativan": "lorazepam", "valium": "diazepam",
    "buspar": "buspirone", "vistaril": "hydroxyzine", "atarax": "hydroxyzine", "ambien": "zolpidem",
    "inderal": "propranolol", "neurontin": "gabapentin",
    "ritalin": "methylphenidate", "concerta": "methylphenidate", "adderall": "amphetamine",
    "vyvanse": "lisdexamfetamine", "strattera": "atomoxetine", "intuniv": "guanfacine",
    # common misspellings seen in reviews
    "setraline": "sertraline", "sertaline": "sertraline", "lexipro": "escitalopram", "welbutrin": "bupropion",
    "seraquel": "quetiapine", "lamictol": "lamotrigine", "cymbalt": "duloxetine", "prozak": "fluoxetine",
}

DOMAIN_POSITIVE = {
    "life saver", "lifesaver", "life changing", "life-changing", "saved my life", "feel like myself",
    "feel normal", "fog lifted", "relief", "relieved", "calm", "calmer", "stable", "stabilized",
    "no side effects", "minimal side effects", "works great", "working well", "helped", "helps",
    "improved", "improvement", "less anxious", "sleep better", "motivated", "energy back", "happy again",
    "remission", "miracle", "grateful", "recommend",
}

DOMAIN_NEGATIVE = {
    "side effect", "side effects", "weight gain", "gained weight", "nausea", "insomnia", "zombie",
    "numb", "emotionally numb", "brain zaps", "withdrawal", "suicidal", "suicidal thoughts", "worse",
    "panic attack", "panic attacks", "headache", "headaches", "dizzy", "dizziness", "fatigue", "tired",
    "exhausted", "sexual side effects", "no libido", "low libido", "akathisia", "restless", "tremor",
    "rash", "hair loss", "stopped taking", "quit taking", "discontinued", "did not work", "didn't work",
    "does not work", "doesn't work", "nightmare", "horrible", "terrible", "awful", "hospital",
}

NEGATIONS = {"not", "no", "never", "n't", "without", "hardly", "barely"}
