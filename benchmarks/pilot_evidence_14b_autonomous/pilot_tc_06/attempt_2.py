from grass.tools import Tools
tools = Tools()

# Inspect the streams vector map
streams_info = tools.g_info(type="vector", map_name="streams", flags="r")

# Inspect the computational region
region_info = tools.g_info(type="region", flags="g")

# Buffer the streams vector map by 100 meters
tools.v_buffer(input="streams", output="pilot_streams_buffer_100m", distances=100)

# Rasterize the buffered vector map
tools.v_to_rast(input="pilot_streams_buffer_100m", output="pilot_streams_buffer_raster", use="cat")
