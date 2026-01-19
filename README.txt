The two datafiles used in the included scripts are located here: 03 - Field Data\IP Survey Data\3Firs\DataFiles

Scripts Located here: 04 - Data Analysis\8575E

04 - Data Analysis contains some *.py files that contain some static methods from the century deposit
data processing tutorial. These classes will get reorganized and finished at a later time they can be
ignored for now.

06 - GIS\01 - Shapefiles contains a few output datafiles to put some measurement points onto a QGIS map
for visual inspection.

GPS_Data.ipynb - retrieves points from L8575E that then are exported as shapefiles and also processes
some elevation data for the Line profile. The output file 8575E_Topo2D.txt contains raw profile z values
as well as gaussian smoothed and cubic spline smoothed, see header in *txt **x(m) z_original(m) z_gauss_sigma0.4(m) z_cubic_s6(m)

L8575E.ipynb - Contains the main data processing flow

