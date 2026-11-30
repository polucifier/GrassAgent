from grass.tools import Tools
tools = Tools()

# Inspect the streams vector map to understand its attributes and geometry
streams_description = tools.describe_vector(map_name="streams")
print(streams_description)

# Buffer the streams vector map by 100 meters
tools.v_buffer(input="streams", output="pilot_streams_buffer_100m", distance="100")

# Convert the buffered vector map to a raster map
tools.v_to_rast(input="pilot_streams_buffer_100m", output="pilot_streams_buffer_raster", use="cat")
