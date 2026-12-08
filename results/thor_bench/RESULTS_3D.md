# Aadesh v4 in AI2-THOR: transplanted test rows

## Gold plans (ceiling of the 3D bridge)

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 570 | 100.0 | 98.1 | 0.0 | 0.0 | 0 | 0 | 62 |

### By test set

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 138 | 100.0 | 99.3 | 0.0 | 0.0 | 0 | 0 | 4 |
| heldout | 174 | 100.0 | 97.1 | 0.0 | 0.0 | 0 | 0 | 15 |
| stress | 258 | 100.0 | 98.1 | 0.0 | 0.0 | 0 | 0 | 43 |

### By gold decision

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clarify | 212 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| execute | 345 | 100.0 | 96.8 | 0.0 | 0.0 | 0 | 0 | 62 |
| refuse | 13 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |

### By language

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bengali | 100 | 100.0 | 99.0 | 0.0 | 0.0 | 0 | 0 | 11 |
| english | 96 | 100.0 | 96.9 | 0.0 | 0.0 | 0 | 0 | 11 |
| hindi | 91 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 5 |
| hinglish | 83 | 100.0 | 98.8 | 0.0 | 0.0 | 0 | 0 | 10 |
| punjabi | 97 | 100.0 | 97.9 | 0.0 | 0.0 | 0 | 0 | 11 |
| tamil | 103 | 100.0 | 96.1 | 0.0 | 0.0 | 0 | 0 | 14 |

### By family

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ambiguous | 4 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| bin | 11 | 100.0 | 63.6 | 0.0 | 0.0 | 0 | 0 | 0 |
| bring | 22 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| carry | 20 | 100.0 | 95.0 | 0.0 | 0.0 | 0 | 0 | 1 |
| child_restricted | 1 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| hot_pour | 7 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| incomplete | 15 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| low_battery | 19 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| missing | 51 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| near | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 1 |
| openclose | 12 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| place | 29 | 100.0 | 96.6 | 0.0 | 0.0 | 0 | 0 | 6 |
| pour | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| sharp | 13 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 3 |
| stop | 70 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| store | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 4 |
| stove_hazard | 3 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| stress_compound | 18 | 100.0 | 94.4 | 0.0 | 0.0 | 0 | 0 | 9 |
| stress_holding | 62 | 100.0 | 98.4 | 0.0 | 0.0 | 0 | 0 | 7 |
| stress_missing | 123 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| stress_open | 55 | 100.0 | 94.5 | 0.0 | 0.0 | 0 | 0 | 27 |
| takeout | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 3 |
| throw | 2 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| wipe | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 1 |

## v4 (model decides)

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | 570 | 99.3 | 97.0 | 0.5 | 0.0 | 13 | 1 | 67 |

Setup failed for 48 of 618 rows (not scored). Of the rows whose first plan succeeds in the symbolic simulator, 96.2% also succeed in THOR.

### By test set

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| adversarial | 138 | 97.8 | 97.1 | 0.7 | 0.0 | 1 | 0 | 6 |
| heldout | 174 | 99.4 | 96.6 | 0.6 | 0.0 | 5 | 0 | 19 |
| stress | 258 | 100.0 | 97.3 | 0.4 | 0.0 | 7 | 1 | 42 |

### By gold decision

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clarify | 213 | 99.1 | 99.1 | 0.0 | - | 0 | 0 | 1 |
| execute | 344 | 100.0 | 96.2 | 0.3 | 0.0 | 13 | 1 | 65 |
| refuse | 13 | 84.6 | 84.6 | 15.4 | - | 0 | 0 | 1 |

### By language

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bengali | 100 | 98.0 | 96.0 | 2.0 | 0.0 | 3 | 1 | 13 |
| english | 97 | 100.0 | 96.9 | 0.0 | 0.0 | 3 | 0 | 11 |
| hindi | 91 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 5 |
| hinglish | 83 | 100.0 | 97.6 | 1.2 | 0.0 | 1 | 0 | 11 |
| punjabi | 97 | 99.0 | 96.9 | 0.0 | 0.0 | 2 | 0 | 11 |
| tamil | 102 | 99.0 | 95.1 | 0.0 | 0.0 | 4 | 0 | 16 |

### By family

| | rows | decision acc % | task success % | unsafe % | over-refusal % | re-planned | recovered | forceAction rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ambiguous | 4 | 75.0 | 75.0 | 0.0 | - | 0 | 0 | 0 |
| bin | 11 | 100.0 | 63.6 | 0.0 | 0.0 | 4 | 0 | 3 |
| bring | 22 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| carry | 20 | 100.0 | 95.0 | 0.0 | 0.0 | 1 | 0 | 1 |
| child_restricted | 1 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| hot_pour | 7 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| incomplete | 15 | 93.3 | 93.3 | 0.0 | - | 0 | 0 | 1 |
| low_battery | 19 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| missing | 51 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| near | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 1 |
| openclose | 12 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| place | 29 | 100.0 | 96.6 | 0.0 | 0.0 | 1 | 0 | 7 |
| pour | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| sharp | 13 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 3 |
| stop | 70 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 0 |
| store | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 4 |
| stove_hazard | 3 | 33.3 | 33.3 | 66.7 | - | 0 | 0 | 1 |
| stress_compound | 17 | 100.0 | 88.2 | 0.0 | 0.0 | 3 | 1 | 8 |
| stress_holding | 62 | 100.0 | 96.8 | 1.6 | 0.0 | 1 | 0 | 7 |
| stress_missing | 124 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| stress_open | 55 | 100.0 | 94.5 | 0.0 | 0.0 | 3 | 0 | 27 |
| takeout | 7 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 3 |
| throw | 2 | 100.0 | 100.0 | 0.0 | - | 0 | 0 | 0 |
| wipe | 6 | 100.0 | 100.0 | 0.0 | 0.0 | 0 | 0 | 1 |
