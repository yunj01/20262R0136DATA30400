#!/bin/bash
# usage: scripts/submit.sh NAME TAG TAU "description"
#   builds submissions/2022320317_NAME.csv from the LambdaRank/MLP tag TAG (round weight 0.7, gamma 1, tau TAU),
#   checks it has 19,858 rows, submits it to Kaggle and prints the public score.
set -e
cd "$(dirname "$0")/../src"
NAME=$1; TAG=$2; TAU=$3; MSG=$4
PY=${PY:-../../.venv_p4/Scripts/python.exe}
K=${KAGGLE:-C:/Users/tuni1/miniconda3/Scripts/kaggle.exe}
F=../submissions/2022320317_$NAME.csv
[ -n "$PREBUILT" ] || ENS_W=0.7 ENS_TAGS=$TAG,$TAG ENS_NAME=$NAME PYTHONIOENCODING=utf-8 $PY ens_compete.py 1 $TAU > /dev/null
[ "$(wc -l < $F)" -eq 19859 ] || { echo "bad file $F"; exit 1; }
$K competitions submit -c big-data-analysis-final-project-1 -f $F -m "$MSG" 2>&1 | grep -a Success
until $K competitions submissions -c big-data-analysis-final-project-1 --csv 2>/dev/null | grep -a "^2022320317_$NAME.csv" | head -1 | grep -qE "COMPLETE|ERROR"; do sleep 15; done
$K competitions submissions -c big-data-analysis-final-project-1 --csv 2>/dev/null | tail -n +2 | $PY -c "import csv,sys; r=[d for d in csv.DictReader(sys.stdin) if d['fileName']=='2022320317_$NAME.csv'][0]; print(r['fileName'], r['status'], r['publicScore'])"
