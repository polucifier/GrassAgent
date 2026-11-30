from grass.tools import Tools
tools = Tools()

tools.r_slope_aspect(elevation="elevation", slope="pilot_slope", aspect=None, format="degrees", precision="FCELL", pcurvature=None, tcurvature=None, dx=None, dy=None, dxx=None, dyy=None, dxy=None, zscale=1.0, min_slope=0.0, nprocs=0, memory=300, flags=None, overwrite=None, verbose=None, quiet=None, superquiet=None)

tools.r_contour(input="elevation", output="pilot_contours", step=10, levels=None, minlevel=None, maxlevel=None, cut=2, flags=None, overwrite=None, verbose=None, quiet=None, superquiet=None)
