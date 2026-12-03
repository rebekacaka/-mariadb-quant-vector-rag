"""Turn one Wikipedia article into passages ("chunks") ready to be embedded.

Wikipedia's plain-text extracts are not clean prose. Formulas arrive as one symbol per line (71%
of the non-empty lines in our corpus), each heading is glued to the paragraph under it, and some
sections (References, See also, ...) are lists of citations rather than content. This module
repairs that and cuts the text into pieces small enough for the embedding model.

What ``chunk_article(title, text, max_words)`` does, step by step:

1. ``clean_formulas``: a run of 3 or more lines of at most 3 characters becomes one
   ``[formula]`` marker; a shorter run becomes a blank line, so paragraph breaks survive.
2. ``sectioned_paragraphs``: split on blank lines, peel ``== Heading ==`` lines off the top of
   each block and remember the current heading. Text over 255 characters inside heading marks is
   kept as body text (one article wraps a whole paragraph in them).
3. Drop the sections listed in ``SKIP_SECTIONS`` and group consecutive paragraphs that share a
   heading. A list is used rather than a dict keyed by heading, because 14 articles reuse a
   heading in two places and a dict would merge them.
4. ``split_long_paragraphs``: a paragraph longer than ``max_words`` is split at sentence ends.
5. ``make_chunks``: pack whole paragraphs into chunks of at most ``max_words`` words. Chunks never
   cross a section boundary and do not overlap.

Each chunk is a dict ``{"title", "section", "text"}``. The text starts with
``"<Title> > <Section>"``, so even a two-line passage carries its context into the embedding.

``split_paragraphs`` is not used any more: it dropped the first paragraph under every heading,
which is the bug ``sectioned_paragraphs`` fixes.

All functions are pure (text in, text out), so ``tests/test_chunking.py`` tests them without a
database or a model.

Usage (as a library):
    from quantrag.chunking import chunk_article
    chunks = chunk_article("Value at risk", article_text, 200)
"""

import re
from typing import Dict, List, Tuple

def split_paragraphs(text: str) -> List[str]:
    paragraphs=[]
    for block in text.split("\n\n"): #here split the article into separate chunks evertime it sees two consecutive newline which is how paragraphs are achieved in plain text 
        block=block.strip() #Strips away any leftover leading or trailing spaces, tabs, or single line breaks 
                            #from both ends of each paragraph block so wont save any whitespace only strings. 

        if block == "" or block.startswith("=="):
            continue 
        paragraphs.append(block)
    return paragraphs

#this funtion makes sure to keep formulas clean and intact. AFter formulas are retrieved from Wikipedia, they tend to split into different single lines one after another 
#hence using a variable run to keep in check how many bad/shot lines pass by in a row and also using a cruical post loop 
#cheek helps us fix if the article ends with a mathematical equation the final if run>=3 outside the loop ensures the trailing "[formula]" merker still gets added before returning  
def clean_formulas(text: str) -> str:
    kept = []
    run = 0
    for line in text.split("\n"):
        if len(line.strip()) <= 3:
            run = run + 1
        else:
            if run >= 3:
                kept.append("[formula]")
            elif run > 0:
                kept.append("")
            run = 0
            kept.append(line)
    if run >= 3:
        kept.append("[formula]")
    return "\n".join(kept)

def make_chunks(paragraphs: List[str], max_words: int) -> List[str]:
    chunks = []
    current = []
    count = 0
    for paragraph in paragraphs:
        n = len(paragraph.split())
        if count + n > max_words and current:
            chunks.append("\n\n".join(current))
            current = []
            count = 0
        current.append(paragraph)
        count = count + n
    if current:
        chunks.append("\n\n".join(current))
    return chunks

def split_long_paragraphs(paragraphs: List[str], max_words: int) -> List[str]:
    result = []
    for paragraph in paragraphs:
        if len(paragraph.split()) > max_words:
            result.extend(re.split(r"(?<=[.!?])\s+", paragraph))
        else:
            result.append(paragraph)
    return result

#carry the current heading as a running variable instead of building a full section tree,
#because it's simple and enough to prefix each chunk with Title > Section, at the cost of losing the nesting of subsections.

def sectioned_paragraphs(text: str) -> List[Tuple[str, str]]:
    heading = "Introduction"
    result = []
    for block in text.split("\n\n"):
        lines = block.strip().split("\n")
        while lines and lines[0].startswith("=="):
            title = lines[0].strip("= ")
            if len(title) > 255:          #a paragraph wrapped in heading marks fixed this line to not miss any articles from uploading
                lines[0] = title          #keep it as body text
                break
            heading = title
            lines = lines[1:]
        body = "\n".join(lines).strip()
        if body != "":
            result.append((heading,body))
    return result


SKIP_SECTIONS = {"References", "External links", "See also", "Further reading",
                 "Notes", "Sources", "Bibliography"}


def chunk_article(title: str, text: str, max_words: int) -> List[Dict[str, str]]:
    text = clean_formulas(text)
    sections = []
    for heading, paragraph in sectioned_paragraphs(text):
        if heading in SKIP_SECTIONS:
            continue
        if sections and sections[-1][0] == heading:
            sections[-1][1].append(paragraph)
        else:
            sections.append((heading, [paragraph]))
    chunks = []
    for heading, paragraphs in sections:
        paragraphs = split_long_paragraphs(paragraphs, max_words)
        for piece in make_chunks(paragraphs, max_words):
            chunks.append({
                "title": title,
                "section": heading,
                "text": title + " > " + heading + "\n\n" + piece,
            })
    return chunks


