from grass.tools import Tools
tools = Tools()

# Inspect the streams vector map
streams_info = tools.describe_vector(map_name="streams")

# Inspect the computational region
region_info = tools.describe_raster(map_name="elevation")

# Buffer the streams vector map by 100 meters
tools.v_buffer(input="streams", output="pilot_streams_buffer_100m", distance="100")

# Rasterize the buffered vector map
tools.v_to_rast(input="pilot_streams_buffer_100m", output="pilot_streams_buffer_raster", use="cat")
