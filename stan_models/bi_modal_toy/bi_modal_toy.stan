data {
  real<lower=0, upper=1> theta;
  ordered[2] mu;
  array[2] real<lower=0> sigma;
}

parameters {
  real y;
}

model {
   target += log_mix(theta, normal_lpdf(y | mu[1], sigma[1]), normal_lpdf(y | mu[2], sigma[2]));
}