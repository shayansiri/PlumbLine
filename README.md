# PlumbLine

I could barely tell the three maps apart

So I took the difference at each sample point before drawing the map

![Sample difference map](Difference.png)

PlumbLine compares three estimates of vertical deflection from MATLAB and puts the results in four Word tables

## Try it

Start with Python 3 and a fresh virtual environment

```sh
python3 -m pip install -r requirements.txt
python3 run.py
python3 -m unittest
```

Open the output folder for 14 maps and 12 scatter plots plus a Word file with four tables

The demo uses synthetic fields so you can run it offline after setup

The method names describe the input columns  
The demo does not run a gravity model

## Bring your own results

```sh
python3 run.py results.mat --out figures
```

Save a MATLAB matrix named `Conventional_Jekeli_Proposed_xi_eta` in a MAT file readable by SciPy

```text
id lat lon height xiCon etaCon xiJek etaJek xiPro etaPro
```

Use degrees for coordinates and meters for ellipsoidal height  
Xi and Eta are in arcseconds

Supply complete latitude rings with at least three longitudes per ring  
The map wraps each ring at 360 degrees and interpolates between neighboring rings  
A regional survey would leave a gap that the renderer would try to fill

## Read the plots

Each component uses the same scale across all three methods

Differences are computed at the sample points before interpolation and shown in milliarcseconds  
Each difference map has its own scale centered on zero

![Full range and central values](Height.png)

The left panel keeps every point  
The right panel zooms in on the smallest 95 percent of absolute differences

The statistics come straight from the samples before interpolation  
Each point has equal weight and the standard deviation uses the sample formula

## Map data

The bundled map layers come from [Natural Earth](https://www.naturalearthdata.com/) at 1 to 50 million scale and are in the public domain
