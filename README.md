# RecreatingRaha
COP5725 Advanced Database Systems Implementation Project  
Ethan Anderson, Ian Spence, Wyatt Granlund

## Reproduction Instructions
Install the project with Python 3.10 or later and execute the following commands.
```bash
git clone https://github.com/the-sam-sepiol/RecreatingRaha.git
cd RecreatingRaha
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m raha_project.evaluation --exp main \
  --datasets hospital flights beers movies_1 rayyan soccer_2000 \
  --budget 20 --runs 10 --seed 42 --output-dir results/20
```
`--output-dir` specifies the output folder and `--budget` specifies the labeling budget.  

To reproduce the standalone dBoost baseline, run dboost-project detect on each original dirty.csv using the model and thresholds from Section 4.2 of our final report.    

**Example for Flights dataset:**
```bash
dboost-project detect datasets/flights/dirty.csv \
  --model gaussian --gaussian-tolerance 1.3 \
  --format json > results/20/flights-dboost.json
```

For reproducing the original Raha comparison, follow the authors' guide in https://github.com/bigdama/raha.
