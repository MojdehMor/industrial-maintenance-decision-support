# Industrial maintenance decision-support framework

This repository contains publicly shareable, modular research code for an
industrial maintenance decision support study. It includes algorithmic
implementations for intervention categorization, prediction of numerical
maintenance outcomes, maintenance-action recommendation, conditional
circularity re-ranking, and aggregate evaluation.

The public implementation retains the methodological structure and evaluation procedures described in the manuscript. Proprietary matching expressions, industrial maintenance records, and reference annotations are withheld due to confidentiality restrictions. Generalized matching patterns are provided to support methodological reproducibility.

## Modules
- `rule_based.py`: Rule-based primary and multi-label secondary intervention extraction, contextual review mechanisms, annotation agreement assessment, and reference-based evaluation, corresponding to Sections 3.2 and 4.3 and Appendix A of the manuscript.
- `modules/categorization.py`: Ordered rule-based action categorization,
  primary/secondary/secondary-required labels, feature preprocessing and
  classification model definitions.
- `modules/regression.py`: Numerical outcome extraction, mixed-feature
  preprocessing and regression model definitions for duration/cost tasks.
- `modules/recommender.py`: Popularity scores, configurable content retrieval,
  SBERT case-based retrieval, internal text+metadata logistic regression,
  weighted fusion and action ranking.
- `modules/circularity.py`: Conditional relative-score-gap reranking.
- `evaluation/cross_validation.py`: Aggregate classification and regression
  cross-validation evaluation.


## Methodology and limitations

The recommender research uses a pretrained SBERT sentence encoder for
incident-text retrieval, an optional categorical business-type gate, nearest
neighbour voting (default 15), and configurable content attributes (age,
business type, and affected component). 
Evaluation supports shuffled five-fold KFold or strict stratified folds,
explicitly configured by the researcher, and reports aggregate Top-1,
HR@k, Precision@k, nDCG@k, MRR and coverage. Numeric outcomes can be assessed
using MAE, RMSE and R²; classification uses accuracy and F1 scores.



## Requirements and integration

The code targets Python 3.10+ and uses NumPy, pandas, scikit-learn and, for the
recommender, sentence-transformers. Required input column names and interfaces
are defined in module function signatures and docstrings. 


