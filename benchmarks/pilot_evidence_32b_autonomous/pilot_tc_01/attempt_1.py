from grass.tools import Tools
tools = Tools()
tools.v_buffer(input="streams", output="pilot_streams_buffer", buffer=200, overwrite=True)
