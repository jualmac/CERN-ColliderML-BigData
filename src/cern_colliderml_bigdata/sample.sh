# Used to pull a certain sample from the ColliderML dataset. Needs to be expanded;
colliderml download \
  --channels ttbar \
  --pileup pu0 \
  --objects tracks,particles \
  --max-events 200 \
  --out /mnt/shared/colliderml_sample