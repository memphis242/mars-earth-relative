# `mars-earth-relative`

```bash
pip install opencv-python numpy
python estimate_earth_mars.py screenshot.png --annotate annotated.png


 abdullaalmosalmi on  ~/git/mars-earth-orbit main
# find . -type f -name '*.png' ! -name '*annotated*' -exec python estimate_earth_mars.py {} \;

Image: ./earth-sun-mars-06-2029.png

Sun px:   (508.0, 472.0)
Earth px: (437.0, 745.0)
Mars px:  (164.0, 742.0)
Sun-centered Earth-Mars angle: 37.29 deg
Estimated distance: 0.9473 AU
Estimated distance: 141.7 million km
Light time: 472.7s, 7.88min

Image: ./earth-sun-mars-03-23-2029.png

Sun px:   (508.0, 472.0)
Earth px: (232.0, 483.0)
Mars px:  (47.0, 499.0)
Sun-centered Earth-Mars angle: 1.07 deg
Estimated distance: 0.5242 AU
Estimated distance: 78.4 million km
Light time: 261.6s, 4.36min

Image: ./earth-sun-mars-12-2028.png

Sun px:   (508.0, 472.0)
Earth px: (609.0, 215.0)
Mars px:  (183.0, 133.0)
Sun-centered Earth-Mars angle: 65.25 deg
Estimated distance: 1.4303 AU
Estimated distance: 214.0 million km
Light time: 713.7s, 11.90min
```
