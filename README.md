# Model 3 training demo (Knight, Statistical MT Workbook §28-33)

IBM Model 3 trained two ways on the same corpus, with every number measured from the run:

- **A, Model 3 alone:** EM counts over all (l+1)^m alignments of every sentence pair.
- **B, the §33 plan:** Model 1 first, then Model 3 with hill climbing from the Model 1 best alignment, counting only over the neighborhood (B2 adds pegging).

Open `index.html` for the results, the alignment box and the English → French box (f̂ = argmax P(f | e)). `corpus.html` lists the corpus.

Corpus: English–French sentence pairs from [Tatoeba](https://tatoeba.org), via [manythings.org/anki](https://www.manythings.org/anki/) (fra-eng.zip, 2026-02-13), licensed CC-BY 2.0 (France).
