### Section 2.1.1
##########################################################
# Create edx and final_holdout_test sets 
##########################################################

# Note: this process could take a couple of minutes

if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

### Section 2.1.2
ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

### Section 2.1.3
set.seed(1, sample.kind="Rounding")

# The final_holdout_test is 10% of the whole 10M dataset
test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Ensure that the movieId and userId from final_holdout_test are in edx set as well
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Reincorporate the rows that were previously removed for the final_holdout_test set back into the edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

## Section 2.2
head(edx)
edx %>% 
  summarise(users_number = n_distinct(userId),
            movies_number = n_distinct(movieId))

# Plot 1: The graph of movie against the rating counts
edx %>%
  count(movieId) %>%
  ggplot(aes(n)) +
  geom_histogram(bins = 25, color = "black") +
  scale_x_log10() +
  xlab("Number of ratings") +
  ylab("Number of movies") +
  ggtitle("Number of ratings received for each movie")

# Plot 2: The graph of user numbers against the movie ratings
edx %>%
  count(userId) %>%
  ggplot(aes(n)) +
  geom_histogram(bins = 25, color = "black") +
  scale_x_log10() +
  xlab("Number of ratings") + 
  ylab("Number of users") +
  ggtitle("Number of ratings contributed by users")

# Different genres are included in this dataset
unique_genres <- edx %>%
  pull(genres) %>%                    
  str_split("\\|") %>%                
  unlist() %>%                       
  unique() %>%                        
  sort() %>%
  tail(-1) # remove "(no genres listed)"
unique_genres

# Plot 3: Total number of genres for each movie
edx %>%
  mutate(n_genres = str_count(genres, "\\|") + 1) %>%
  count(n_genres) %>%
  ggplot(aes(x = n_genres, y = n)) +
  geom_col(fill = "black") +
  labs(x = "Number of genres per movie",
       y = "Number of movies",
       title = "Genres per movie in general")

### Section 2.3.1
## Extract the time features for edx dataset
edx <- edx %>%
  mutate(year_released = as.numeric(str_extract(title, "\\((\\d{4})\\)", group = 1)),
         rating_date = as.POSIXct(timestamp, origin = "1970-01-01"),
         rating_week = round_date(rating_date, "week"))

test_index <- createDataPartition(y = edx$rating, times = 1, p = 0.2, list = FALSE)
train_set <- edx[-test_index,]
test_set <- edx[test_index,]

test_set <- test_set %>%
  semi_join(train_set, by = "userId") %>%
  semi_join(train_set, by = "movieId")

### Section 2.3.2
RMSE <- function(predicted_ratings, true_ratings){
  sqrt(mean((predicted_ratings - true_ratings)^2, na.rm = TRUE))
}

### Section 2.3.3
# Average movie ratings among all users
mu <- mean(train_set$rating)
mu

# Computed RMSE
rmse <- RMSE(mu, test_set$rating)
rmse

rmse_results <- tibble(method = "Average movie rating model", RMSE = rmse)
rmse_results %>% knitr::kable()

### Section 2.3.4
# Least square estimates is the average of movie rating - mu for every movie i 
movie_avgs <- train_set %>%
  group_by(movieId) %>%
  summarise(b_i = mean(rating - mu))

# The plot illustrating movie effect
movie_avgs %>% 
  qplot(b_i, geom = "histogram", bins = 15, data = ., color = I("black"),
        ylab = "Number of movies", main = "Histogram of b_i")

# Predictions made using the edx test set
predicted_ratings <- mu + test_set %>%
  left_join(movie_avgs, by='movieId') %>%
  pull(b_i)

# RMSE considering the movie effect
movie_rmse <- RMSE(predicted_ratings, test_set$rating)
movie_rmse

rmse_results <- bind_rows(rmse_results,
                          tibble(method = "Movie effect model", RMSE = movie_rmse))
rmse_results %>% knitr::kable()

### Section 2.3.5
# Least square estimates is the average of movie rating - mu - b_i for every user u
user_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarise(b_u = mean(rating - mu - b_i))

# The plot illustrating user effect
user_avgs %>% 
  qplot(b_u, geom = "histogram", bins = 25, data = ., color = I("black"),
        ylab = "Counts", main = "Histogram of b_u")

# Updated predictions made using the edx test set
predict_ratings <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  mutate(pred = mu + b_i + b_u) %>%
  pull(pred)

# RMSE considering both the movie and the user effect
movie_user_rmse <- RMSE(predict_ratings, test_set$rating)
movie_user_rmse

rmse_results <- bind_rows(rmse_results,
                          tibble(method = "Movie & user effects model", 
                                 RMSE = movie_user_rmse))
rmse_results %>% knitr::kable()

### Section 2.3.6 
# The genre effect is estimated
genre_avgs <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  group_by(genres) %>%
  summarise(b_g = mean(rating - mu - b_i - b_u))

# The plot illustrating user effect
genre_avgs %>% 
  qplot(b_g, geom = "histogram", bins = 25, data = ., color = I("black"),
        ylab = "Counts", main = "Histogram of b_g")

# Updated predictions made using the edx test set
predict_ratings <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  mutate(pred = mu + b_i + b_u + b_g) %>%
  pull(pred)

# RMSE considering both the movie and the user effect
movie_user_genre_rmse <- RMSE(predict_ratings, test_set$rating)
movie_user_genre_rmse

rmse_results <- bind_rows(rmse_results,
                          tibble(method = "Movie, user & genre effects model", 
                                 RMSE = movie_user_genre_rmse))
rmse_results %>% knitr::kable()

### Section 2.3.7
# The year-released effect
b_y <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  group_by(year_released) %>%
  summarise(b_y = mean(rating - mu - b_i - b_u - b_g))

# The rating-date effect (by weeks)
b_w <- train_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  group_by(rating_week) %>%
  summarise(b_w = mean(rating - mu - b_i - b_u - b_g))

# Updated model with time effect using the edx test set
predict_ratings <- test_set %>%
  left_join(movie_avgs, by = "movieId") %>%
  left_join(user_avgs, by = "userId") %>%
  left_join(genre_avgs, by = "genres") %>%
  left_join(b_y, by = "year_released") %>%
  left_join(b_w, by = "rating_week") %>%
  mutate(pred = mu + b_i + b_u + b_g + b_y + b_w) %>%
  pull(pred)

# RMSE after considering these effects
movie_user_genre_time_rmse <- RMSE(predict_ratings, test_set$rating)
movie_user_genre_time_rmse

rmse_results <- bind_rows(rmse_results,
                          tibble(method = "Movie, user, genre & time effects model", 
                                 RMSE = movie_user_genre_time_rmse))
rmse_results %>% knitr::kable()

### Section 2.3.8
# Fitting regularized model with different lambda, and calculating RMSE using test set
lambdas <- seq(4, 6, 0.1)

rmses <- sapply(lambdas, function(l){
  mu <- mean(train_set$rating)
  b_i <- train_set %>%
    group_by(movieId) %>%
    summarise(b_i = sum(rating - mu)/(n() + l))
  
  b_u <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    group_by(userId) %>%
    summarise(b_u = sum(rating - mu - b_i)/(n() + l))
  
  b_g <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    group_by(genres) %>%
    summarise(b_g = sum(rating - mu - b_i - b_u)/(n() + l))
  
  b_y <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    left_join(b_g, by = "genres") %>%
    group_by(year_released) %>%
    summarise(b_y = sum(rating - mu - b_i - b_u - b_g)/(n() + l))
  
  b_w <- train_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    left_join(b_g, by = "genres") %>%
    group_by(rating_week) %>%
    summarise(b_w = sum(rating - mu - b_i - b_u - b_g)/(n() + l))
  
  predict_ratings <- test_set %>%
    left_join(b_i, by = "movieId") %>%
    left_join(b_u, by = "userId") %>%
    left_join(b_g, by = "genres") %>%
    left_join(b_y, by = "year_released") %>%
    left_join(b_w, by = "rating_week") %>%
    mutate(pred = mu + b_i + b_u + b_g + b_y + b_w) %>%
    pull(pred)
  
  return(RMSE(predict_ratings, test_set$rating))
})

# The plot of rmses against lambdas
qplot(lambdas, rmses)

# Finding the optimal lambda
lambda <- lambdas[which.min(rmses)]
lambda

# Using optimal lambda for regularization
lambda

mu <- mean(train_set$rating)
movie_reg_avgs <- train_set %>%
  group_by(movieId) %>%
  summarise(b_i = sum(rating - mu)/(n() + lambda))

user_reg_avgs <- train_set %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  group_by(userId) %>%
  summarise(b_u = sum(rating - mu - b_i)/(n() + lambda))

genre_reg_avgs <- train_set %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  left_join(user_reg_avgs, by = "userId") %>%
  group_by(genres) %>%
  summarise(b_g = sum(rating - mu - b_i - b_u)/(n() + lambda))

year_reg <- train_set %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  left_join(user_reg_avgs, by = "userId") %>%
  left_join(genre_reg_avgs, by = "genres") %>%
  group_by(year_released) %>%
  summarise(b_y = sum(rating - mu - b_i - b_u - b_g)/(n() + lambda))

week_reg <- train_set %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  left_join(user_reg_avgs, by = "userId") %>%
  left_join(genre_reg_avgs, by = "genres") %>%
  group_by(rating_week) %>%
  summarise(b_w = sum(rating - mu - b_i - b_u - b_g)/(n() + lambda))

predict_ratings <- test_set %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  left_join(user_reg_avgs, by = "userId") %>%
  left_join(genre_reg_avgs, by = "genres") %>%
  left_join(year_reg, by = "year_released") %>%
  left_join(week_reg, by = "rating_week") %>%
  mutate(pred = mu + b_i + b_u + b_g + b_y + b_w) %>%
  pull(pred)

reg_rmse <- RMSE(predict_ratings, test_set$rating)
reg_rmse

rmse_results <- bind_rows(rmse_results,
                          tibble(method = "Movie, user, genre & time effects model (regularized)",
                                 RMSE = reg_rmse))
rmse_results %>% knitr::kable()


# Section 3 Results
# Extract the time features
final_holdout_test <- final_holdout_test %>%
  mutate(year_released = as.numeric(str_extract(title, "\\((\\d{4})\\)", group = 1)),
         rating_date = as.POSIXct(timestamp, origin = "1970-01-01"),
         rating_week = round_date(rating_date, "week"))

predict_final <- final_holdout_test %>%
  left_join(movie_reg_avgs, by = "movieId") %>%
  left_join(user_reg_avgs, by = "userId") %>%
  left_join(genre_reg_avgs, by = "genres") %>%
  left_join(year_reg, by = "year_released") %>%
  left_join(week_reg, by = "rating_week") %>%
  mutate(pred = mu + b_i + b_u + b_g + b_y + b_w) %>%
  pull(pred)

final_rmse <- RMSE(predict_final, final_holdout_test$rating) 

# Final RMSE evaluation 
final_rmse_results <- tibble(method = "Final model (regularized)", RMSE = final_rmse)
final_rmse_results %>% knitr::kable()