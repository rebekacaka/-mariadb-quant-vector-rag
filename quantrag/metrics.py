# finds the 1-based rank of the first passage belonging to the target article
# returns None if the article never shows up in the returned list
def first_position(article_ids, wanted):
    position = 1
    for article_id in article_ids:
        if article_id == wanted:
            return position
        position = position + 1
    return None


# classifies a retrieval result for one question into confused, found, or missed
# checks if the rival ranked higher than the correct article inside the top k first
def verdict(correct_pos, rival_pos, k=5):
    if rival_pos is not None and rival_pos <= k:
        if correct_pos is None or rival_pos < correct_pos:
            return "confused"
    if correct_pos is not None and correct_pos <= k:
        return "found"
    return "missed"