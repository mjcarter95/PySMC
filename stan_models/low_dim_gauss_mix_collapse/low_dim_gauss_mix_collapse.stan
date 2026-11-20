data {
  int<lower=0> N;
  vector[N] y;
  real<lower=0, upper=1> phi;
}
parameters {
  vector[2] mu;
  array[2] real<lower=0> sigma;
  real<lower=0, upper=1> theta;
}
model {
  sigma ~ normal(0, 2);
  mu ~ normal(0, 2);
  theta ~ beta(5, 5);
  // Tempered likelihood: phi multiplies the whole mixture log likelihood, so the target is
  // log prior + phi * log likelihood (phi inside log_mix would temper each component).
  for (n in 1 : N) 
    target += phi * log_mix(theta, normal_lpdf(y[n] | mu[1], sigma[1]),
                            normal_lpdf(y[n] | mu[2], sigma[2]));
}