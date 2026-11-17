data {
	array[20] int y1;
	array[20] int y2;
}
 
 parameters {
   real<lower=0, upper=1> theta1;
   real<lower=0, upper=1> theta2;
 }
 
 model {  
   theta1 ~ beta(1, 1);
   theta2 ~ beta(1, 1);
   y1 ~ bernoulli(theta1);
   y2 ~ bernoulli(theta2); 
 }
 
 generated quantities {
 }
 