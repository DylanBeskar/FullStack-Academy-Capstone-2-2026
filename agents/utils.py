

def select_category(text):

    if "low" in text.lower():
        return "low"
    elif "medium" in text.lower():
        return "medium"
    elif "high" in text.lower():
        return "high"
    else:
        return "critical"