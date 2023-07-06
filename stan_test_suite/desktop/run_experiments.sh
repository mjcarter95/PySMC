#!/bin/bash

while read p; do
  $p
done < "experiments.txt"