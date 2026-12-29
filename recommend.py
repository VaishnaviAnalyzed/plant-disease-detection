RULES = [  # first match wins
 ("healthy", "No disease detected. Keep monitoring and avoid wetting the leaves."),
 ("late_blight", "Remove infected plants quickly. Apply a late-blight fungicide such as chlorothalonil or mancozeb."),
 ("early_blight", "Remove lower infected leaves, mulch, and apply chlorothalonil or a copper fungicide."),
 ("bacterial", "Apply a copper-based bactericide, use clean seed and avoid overhead watering."),
 ("leaf_mold", "Improve airflow, lower humidity and apply a labelled fungicide."),
 ("septoria", "Remove spotted leaves and apply chlorothalonil or copper fungicide."),
 ("spider", "Spray water under leaves, then use insecticidal soap or a miticide."),
 ("target", "Improve airflow and apply a labelled fungicide."),
 ("virus", "No cure. Remove infected plants and control whiteflies or aphids."),
]

def advise(label):
    key = label.lower().replace(" ", "_")
    return next((t for k, t in RULES if k in key), "Consult a local agriculture officer.")
