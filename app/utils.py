

def match_classificaton(num):
    # Matches the complaint number with the complaint string

    match num:
        case 0:
            return "Delivery Delay"
        case 1:
            return "Damaged Goods"
        case 2:
            return "Missing Items"
        case 3:
            return "Pricing Error"
        case 4:
            return "Service Complaint"
        case 5:
            return "Quality Issues"
        case 6:
            return "Poor Communication"
        case 7:
            return "Documentation Error"