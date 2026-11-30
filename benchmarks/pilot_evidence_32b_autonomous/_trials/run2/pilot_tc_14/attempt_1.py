from grass.tools import Tools
tools = Tools()
tools.v_clean(input="roadsmajor", output="roadsmajor_clean", tool="rm_duplicates", threshold="1", type="line")
tools.v_clean(input="roadsmajor_clean", output="roadsmajor_snap", tool="snap", threshold="1", type="point,line")
tools.v_category(map="roadsmajor_snap", option="delcat", layer="1")
tools.v_category(map="roadsmajor_snap", option="addcat", layer="1")
tools.v_category(map="roadsmajor_snap", option="reclass", layer="1", rule="-")
tools.g_rename(vector="roadsmajor_snap", output="pilot_roads_clean")
