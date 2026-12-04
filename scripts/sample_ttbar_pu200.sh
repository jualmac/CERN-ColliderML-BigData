# Used to pull a certain sample from the ColliderML dataset. Needs to be expanded -> Change max events;
colliderml download \
  --channels ttbar \
  --pileup pu200 \
  --objects tracks,particles \
  --max-events 200 \
  --out /mnt/shared/colliderml_sample