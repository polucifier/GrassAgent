from grass.tools import Tools
tools = Tools()
tools.v_clean(input="roadsmajor", output="roadsmajor_clean", tool="rmdupl", threshold=0.0001, flags="c", overwrite=True)
tools.v_clean(input="roadsmajor_clean", output="pilot_roads_clean", tool="snap", threshold=1, flags="c", overwrite=True)
