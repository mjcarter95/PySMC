#!/bin/bash

while IFS= read -r command; do
  eval "$command" 
done < "experiments.txt"