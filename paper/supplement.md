# GeoTree — Supplementary Results Report

## Dataset
- Total trees: **1140**
- Overhead crops: 1140
- Street crops: 625
- Both views: **625**

### Per (city, species) counts

```
species_label  acer rubrum  ginkgo biloba  gleditsia triacanthos  lagerstroemia indica  liquidambar styraciflua  magnolia grandiflora  platanus x acerifolia  pyrus calleryana  ulmus parvifolia  zelkova serrata
city                                                                                                                                                                                                             
NYC                     60             60                     60                     0                       60                    60                     60                60                60               60
SF                      60             60                     60                    60                       60                    60                     60                60                60               60
```

### Split sizes (both-views subset)
```
species_label  acer rubrum  ginkgo biloba  gleditsia triacanthos  lagerstroemia indica  liquidambar styraciflua  magnolia grandiflora  platanus x acerifolia  pyrus calleryana  ulmus parvifolia  zelkova serrata
split                                                                                                                                                                                                            
test                    11             13                     15                    12                        8                    13                     12                 9                 7               12
train                   33             59                     43                    39                       39                    40                     42                51                55               49
val                      7              8                      6                     2                        8                     9                      4                 7                 9                3
```

## Classes
acer rubrum, ginkgo biloba, gleditsia triacanthos, lagerstroemia indica, liquidambar styraciflua, magnolia grandiflora, platanus x acerifolia, pyrus calleryana, ulmus parvifolia, zelkova serrata

## Results
### aerial_only / full (n=112)

- top-1 = **0.179**  95% CI [0.1071428582072258, 0.25]
- macro F1 = **0.175**  95% CI [0.10409598052501678, 0.2338414192199707]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.167 | 0.182 | 0.174 | 11 |
| ginkgo biloba | 0.143 | 0.231 | 0.176 | 13 |
| gleditsia triacanthos | 0.250 | 0.067 | 0.105 | 15 |
| lagerstroemia indica | 0.500 | 0.333 | 0.400 | 12 |
| liquidambar styraciflua | 0.071 | 0.125 | 0.091 | 8 |
| magnolia grandiflora | 0.200 | 0.154 | 0.174 | 13 |
| platanus x acerifolia | 0.455 | 0.417 | 0.435 | 12 |
| pyrus calleryana | 0.000 | 0.000 | 0.000 | 9 |
| ulmus parvifolia | 0.053 | 0.143 | 0.077 | 7 |
| zelkova serrata | 0.200 | 0.083 | 0.118 | 12 |

Selective accuracy:
- cov_1.00: 0.179
- cov_0.80: 0.189
- cov_0.60: 0.209
- cov_0.40: 0.267

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      2      3      0      1      1      0      1      2      0      1
  gink      0      3      0      1      2      2      0      1      3      1
  gled      1      2      1      0      2      2      1      0      6      0
  lage      1      2      1      4      2      0      0      2      0      0
  liqu      2      2      0      0      1      1      1      0      1      0
  magn      2      3      0      0      2      2      0      1      2      1
  plat      0      2      1      0      2      0      5      0      2      0
  pyru      4      1      1      0      0      0      0      0      2      1
  ulmu      0      1      0      2      1      0      1      1      1      0
  zelk      0      2      0      0      1      3      2      1      2      1
```

### street_only / full (n=112)

- top-1 = **0.161**  95% CI [0.0982142835855484, 0.2321428507566452]
- macro F1 = **0.160**  95% CI [0.09617198258638382, 0.21926546096801758]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.286 | 0.182 | 0.222 | 11 |
| ginkgo biloba | 0.188 | 0.231 | 0.207 | 13 |
| gleditsia triacanthos | 0.143 | 0.067 | 0.091 | 15 |
| lagerstroemia indica | 0.364 | 0.333 | 0.348 | 12 |
| liquidambar styraciflua | 0.182 | 0.250 | 0.211 | 8 |
| magnolia grandiflora | 0.067 | 0.077 | 0.071 | 13 |
| platanus x acerifolia | 0.400 | 0.333 | 0.364 | 12 |
| pyrus calleryana | 0.000 | 0.000 | 0.000 | 9 |
| ulmus parvifolia | 0.059 | 0.143 | 0.083 | 7 |
| zelkova serrata | 0.000 | 0.000 | 0.000 | 12 |

Selective accuracy:
- cov_1.00: 0.161
- cov_0.80: 0.167
- cov_0.60: 0.179
- cov_0.40: 0.178

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      2      0      3      1      0      1      0      2      2      0
  gink      2      3      0      1      0      4      2      1      0      0
  gled      1      4      1      1      0      0      1      2      4      1
  lage      0      0      1      4      0      2      0      3      2      0
  liqu      0      0      0      3      2      0      1      1      0      1
  magn      0      3      0      1      3      1      0      0      3      2
  plat      1      2      0      0      1      2      4      2      0      0
  pyru      0      3      1      0      1      0      1      0      3      0
  ulmu      1      0      0      0      1      1      1      1      1      1
  zelk      0      1      1      0      3      4      0      1      2      0
```

### fusion_concat / full (n=112)

- top-1 = **0.196**  95% CI [0.125, 0.2767857015132904]
- macro F1 = **0.189**  95% CI [0.1166931539773941, 0.2554638683795929]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.182 | 0.182 | 0.182 | 11 |
| ginkgo biloba | 0.235 | 0.308 | 0.267 | 13 |
| gleditsia triacanthos | 0.200 | 0.067 | 0.100 | 15 |
| lagerstroemia indica | 0.364 | 0.333 | 0.348 | 12 |
| liquidambar styraciflua | 0.091 | 0.125 | 0.105 | 8 |
| magnolia grandiflora | 0.100 | 0.077 | 0.087 | 13 |
| platanus x acerifolia | 0.308 | 0.333 | 0.320 | 12 |
| pyrus calleryana | 0.111 | 0.111 | 0.111 | 9 |
| ulmus parvifolia | 0.111 | 0.286 | 0.160 | 7 |
| zelkova serrata | 0.286 | 0.167 | 0.211 | 12 |

Selective accuracy:
- cov_1.00: 0.196
- cov_0.80: 0.200
- cov_0.60: 0.254
- cov_0.40: 0.289

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      2      2      1      1      1      0      1      3      0      0
  gink      1      4      0      3      0      2      1      0      1      1
  gled      3      0      1      0      1      1      0      1      8      0
  lage      0      2      1      4      3      2      0      0      0      0
  liqu      1      1      0      2      1      0      2      1      0      0
  magn      1      3      1      0      2      1      1      1      1      2
  plat      0      2      0      0      0      2      4      1      1      2
  pyru      2      2      0      0      2      0      0      1      2      0
  ulmu      1      0      1      0      0      1      2      0      2      0
  zelk      0      1      0      1      1      1      2      1      3      2
```

### fusion_concat_dropped / no_overhead (n=112)

- top-1 = **0.134**  95% CI [0.0714285746216774, 0.1964285671710968]
- macro F1 = **0.127**  95% CI [0.06728345900774002, 0.18041130900382996]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.200 | 0.091 | 0.125 | 11 |
| ginkgo biloba | 0.056 | 0.077 | 0.065 | 13 |
| gleditsia triacanthos | 0.400 | 0.133 | 0.200 | 15 |
| lagerstroemia indica | 0.333 | 0.500 | 0.400 | 12 |
| liquidambar styraciflua | 0.182 | 0.250 | 0.211 | 8 |
| magnolia grandiflora | 0.000 | 0.000 | 0.000 | 13 |
| platanus x acerifolia | 0.250 | 0.167 | 0.200 | 12 |
| pyrus calleryana | 0.000 | 0.000 | 0.000 | 9 |
| ulmus parvifolia | 0.000 | 0.000 | 0.000 | 7 |
| zelkova serrata | 0.062 | 0.083 | 0.071 | 12 |

Selective accuracy:
- cov_1.00: 0.134
- cov_0.80: 0.133
- cov_0.60: 0.134
- cov_0.40: 0.067

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      1      2      1      1      0      2      1      0      2      1
  gink      1      1      0      4      0      4      0      0      2      1
  gled      1      5      2      0      1      1      1      1      2      1
  lage      1      1      0      6      1      0      0      1      1      1
  liqu      0      1      0      3      2      0      1      0      0      1
  magn      0      3      0      2      2      0      0      0      2      4
  plat      0      1      0      0      1      2      2      0      3      3
  pyru      0      3      1      0      1      0      1      0      2      1
  ulmu      1      0      0      0      1      2      1      0      0      2
  zelk      0      1      1      2      2      2      1      0      2      1
```

### fusion_concat_dropped / no_street (n=112)

- top-1 = **0.125**  95% CI [0.07120536267757416, 0.1875]
- macro F1 = **0.128**  95% CI [0.06460753083229065, 0.18706774711608887]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.182 | 0.182 | 0.182 | 11 |
| ginkgo biloba | 0.105 | 0.154 | 0.125 | 13 |
| gleditsia triacanthos | 0.143 | 0.067 | 0.091 | 15 |
| lagerstroemia indica | 0.500 | 0.250 | 0.333 | 12 |
| liquidambar styraciflua | 0.056 | 0.125 | 0.077 | 8 |
| magnolia grandiflora | 0.000 | 0.000 | 0.000 | 13 |
| platanus x acerifolia | 0.375 | 0.250 | 0.300 | 12 |
| pyrus calleryana | 0.000 | 0.000 | 0.000 | 9 |
| ulmus parvifolia | 0.042 | 0.143 | 0.065 | 7 |
| zelkova serrata | 0.143 | 0.083 | 0.105 | 12 |

Selective accuracy:
- cov_1.00: 0.125
- cov_0.80: 0.133
- cov_0.60: 0.134
- cov_0.40: 0.178

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      2      2      0      0      1      0      1      4      0      1
  gink      1      2      0      2      2      0      1      0      3      2
  gled      1      2      1      0      3      0      0      1      7      0
  lage      1      2      1      3      3      0      0      1      1      0
  liqu      0      2      2      0      1      0      2      0      1      0
  magn      1      3      1      1      1      0      0      2      2      2
  plat      1      2      0      0      2      0      3      0      4      0
  pyru      3      2      0      0      1      0      0      0      2      1
  ulmu      1      0      2      0      2      0      1      0      1      0
  zelk      0      2      0      0      2      0      0      4      3      1
```

### fusion_concat_dropped / full (n=112)

- top-1 = **0.205**  95% CI [0.1339285671710968, 0.2857142984867096]
- macro F1 = **0.206**  95% CI [0.13477304577827454, 0.2714708149433136]

Per-class:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| acer rubrum | 0.100 | 0.091 | 0.095 | 11 |
| ginkgo biloba | 0.118 | 0.154 | 0.133 | 13 |
| gleditsia triacanthos | 0.375 | 0.200 | 0.261 | 15 |
| lagerstroemia indica | 0.500 | 0.500 | 0.500 | 12 |
| liquidambar styraciflua | 0.222 | 0.250 | 0.235 | 8 |
| magnolia grandiflora | 0.125 | 0.077 | 0.095 | 13 |
| platanus x acerifolia | 0.364 | 0.333 | 0.348 | 12 |
| pyrus calleryana | 0.222 | 0.222 | 0.222 | 9 |
| ulmus parvifolia | 0.053 | 0.143 | 0.077 | 7 |
| zelkova serrata | 0.111 | 0.083 | 0.095 | 12 |

Selective accuracy:
- cov_1.00: 0.205
- cov_0.80: 0.189
- cov_0.60: 0.224
- cov_0.40: 0.200

Confusion matrix (rows = true, cols = predicted):
```
         acer   gink   gled   lage   liqu   magn   plat   pyru   ulmu   zelk
  acer      1      3      1      1      0      1      1      3      0      0
  gink      1      2      0      3      1      2      1      0      2      1
  gled      2      1      3      0      1      3      0      0      5      0
  lage      1      1      1      6      2      0      0      1      0      0
  liqu      1      1      0      2      2      0      1      0      0      1
  magn      2      2      1      0      1      1      0      0      3      3
  plat      0      3      0      0      0      0      4      0      2      3
  pyru      1      2      0      0      1      0      0      2      3      0
  ulmu      1      0      2      0      0      1      2      0      1      0
  zelk      0      2      0      0      1      0      2      3      3      1
```
