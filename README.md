# land-surface-evolution-sim
This repository contains scripts which produce a simulation of land surface evolution. This is achieved by a "raindrop" system in which packets of precipitation


Future work:
 - could potentially combine droplets? It'd be interesting to implement this and then plot the droplets with scatter and the marker size se by droplet mass/size
 - right now, the erode/deposit is affecting the wrap around index on the other side of the raster
 - could have a meta class of the droplets called storm and have that do much of the housekeeping like generating
   - could do things like storm.run_and_animate()