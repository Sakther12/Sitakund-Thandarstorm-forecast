# Load the data
rm(list=ls())
# Load necessary libraries
library(forecast)
library(prophet)
library(rugarch)
library(Metrics)
library(ggplot2)
library(lubridate)
library(zoo)
library(tidyr)
library(dplyr)
library(e1071)
#library(itsmr)
library(tseries)  
library(lmtest)

#file.choose()
D <- read.csv("H:\\thesis data\\Sitakunda daily thanderstorm.csv", header = TRUE)
head(D)
tail(D)
# Convert the second column (thunderstorm data) to a time series object
D_ts <- ts(D[,2], frequency = 365, start = c(1981,1))
#D_ts= tsclean(D)
head(D_ts)
#write.csv(D_ts, file='D_ts.csv')
sum(is.na(D_ts))
#sum(is.na(train_data))




library(e1071)

# Basic descriptive statistics for thunderstorm counts
summary_stats <- data.frame(
  Count = length(D_ts),
  Min = min(D_ts, na.rm = TRUE),
  Max = max(D_ts, na.rm = TRUE),
  Mean = mean(D_ts, na.rm = TRUE),
  Median = median(D_ts, na.rm = TRUE),
  SD = sd(D_ts, na.rm = TRUE),
  Variance = var(D_ts, na.rm = TRUE),
  Skewness = e1071::skewness(D_ts, na.rm = TRUE),
  Kurtosis = e1071::kurtosis(D_ts, na.rm = TRUE)
)

print(summary_stats)


# Set up a plotting layout for two plots in one row
par(mfrow = c(1, 2))  
acf(D_ts, main = "ACF Plot")
pacf(D_ts, main = "PACF Plot")
par(mfrow = c(1, 1))



# Perform the Augmented Dickey-Fuller Test
adf_test <- adf.test(D_ts, alternative = "stationary")
print(adf_test)
kpss_test <- kpss.test(D_ts)
print(kpss_test)




# Split into train and test sets (70% training, 30% testing)
total_length <- length(D_ts)
train_length <- floor(total_length * 0.7)  # 70% of the data
#10993
# Training data: from start to the 70% point
train_data <- ts(D_ts[1:train_length], frequency = 365, start = c(1981,1))

# Test data: from the 70% point to the end
test_data <- ts(D_ts[(train_length + 1):total_length], frequency = 365,
                start = c(1981 + floor(train_length / 365), (train_length %% 365)/365 + 1))


# Fit ETS model

ets_model <- ets(train_data)
test(ets_model$residuals)

residuals_ets <- residuals(ets_model)
par(mfrow = c(2, 2))
plot(residuals_ets, main = "Time Plot of Residuals", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_ets, main = "ACF of Residuals")
pacf(residuals_ets, main = "PACF of Residuals")
qqnorm(residuals_ets, main = "Normal Q-Q Plot")
qqline(residuals_ets, col = "red")
par(mfrow = c(1, 1))




###
# Fit ARIMA model
arima_model <- auto.arima(train_data)
test(arima_model$residuals)
residuals_arima <- residuals(arima_model)
par(mfrow = c(2, 2))
plot(residuals_arima, main = "Time Plot of Residuals (ARIMA)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_arima, main = "ACF of Residuals (ARIMA)")
pacf(residuals_arima, main = "PACF of Residuals (ARIMA)")
qqnorm(residuals_arima, main = "Normal Q-Q Plot (ARIMA)")
qqline(residuals_arima, col = "red")
par(mfrow = c(1, 1))





#stl_ets
stl_decomposition <- stl(train_data, s.window = "periodic")
stl_ets_model <- ets(seasadj(stl_decomposition))
test(stl_ets_model$residuals)

residuals_stl_ets <- residuals(stl_ets_model)
par(mfrow = c(2, 2))
plot(residuals_stl_ets, main = "Time Plot of Residuals (STL + ETS)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_stl_ets, main = "ACF of Residuals (STL + ETS)")
pacf(residuals_stl_ets, main = "PACF of Residuals (STL + ETS)")
qqnorm(residuals_stl_ets, main = "Normal Q-Q Plot (STL + ETS)")
qqline(residuals_stl_ets, col = "red")
par(mfrow = c(1, 1))



# STL_ARIMA
stl_decomposition <- stl(train_data, s.window = "periodic")

stl_arima_model <- auto.arima(seasadj(stl_decomposition))
test(stl_arima_model$residuals)

residuals_stl_arima <- residuals(stl_arima_model)
par(mfrow = c(2, 2))
plot(residuals_stl_arima, main = "Time Plot of Residuals (STL + ARIMA)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_stl_arima, main = "ACF of Residuals (STL + ARIMA)")
pacf(residuals_stl_arima, main = "PACF of Residuals (STL + ARIMA)")
qqnorm(residuals_stl_arima, main = "Normal Q-Q Plot (STL + ARIMA)")
qqline(residuals_stl_arima, col = "red")
par(mfrow = c(1, 1))



# Fit TBATS model
tbats_model <- tbats(train_data)
test(tbats_model$errors)

residuals_tbats <- residuals(tbats_model)
par(mfrow = c(2, 2))
plot(residuals_tbats, main = "Time Plot of Residuals (TBATS)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_tbats, main = "ACF of Residuals (TBATS)")
pacf(residuals_tbats, main = "PACF of Residuals (TBATS)")

qqnorm(residuals_tbats, main = "Normal Q-Q Plot (TBATS)")
qqline(residuals_tbats, col = "red")
par(mfrow = c(1, 1))





# Prepare data for Prophet

df <- data.frame(ds = seq.Date(from = as.Date("1981-01-01"), by = "day", length.out = length(train_data)),
                 y = as.numeric(train_data))

# Fit Prophet model
prophet_model <- prophet(df)
test(prophet_model$errors)
# Make forecast
future <- make_future_dataframe(prophet_model, periods = 365)
prophet_forecast <- predict(prophet_model, future)

# Calculate residuals
residuals_prophet <- df$y - prophet_forecast$yhat[1:length(df$y)]
par(mfrow = c(2, 2))
plot(residuals_prophet, main = "Time Plot of Residuals (Prophet)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_prophet, main = "ACF of Residuals (Prophet)")
pacf(residuals_prophet, main = "PACF of Residuals (Prophet)")

qqnorm(residuals_prophet, main = "Normal Q-Q Plot (Prophet)")
qqline(residuals_prophet, col = "red")
par(mfrow = c(1, 1))






# Specify GARCH model
spec <- ugarchspec(variance.model = list(model = "sGARCH"),
                   mean.model = list(armaOrder = c(1, 1), include.mean = TRUE))

garch_model <- ugarchfit(spec = spec, data = train_data)
test(garch_model$errors)
std_residuals_garch <- residuals(garch_model, standardize = TRUE)
par(mfrow = c(2, 2))
plot(std_residuals_garch, main = "Time Plot of Residuals (GARCH)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(std_residuals_garch, main = "ACF of Residuals (GARCH)")
pacf(std_residuals_garch, main = "PACF of Residuals (GARCH)")
qqnorm(std_residuals_garch, main = "Normal Q-Q Plot (GARCH)")
qqline(std_residuals_garch, col = "red")
par(mfrow = c(1, 1))



## SVM

svm_model <- svm(train_data ~ time(train_data))  
test(svm_model$residuals)
# Calculate Residuals
residuals_svm <- train_data - predict(svm_model)

# Plot Residual Diagnostics
par(mfrow = c(2, 2))
plot(residuals_svm, main = "Time Plot of Residuals (SVM)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
acf(residuals_svm, main = "ACF of Residuals (SVM)")
pacf(residuals_svm, main = "PACF of Residuals (SVM)")
qqnorm(residuals_svm, main = "Normal Q-Q Plot (SVM)")
qqline(residuals_svm, col = "red")
par(mfrow = c(1, 1))


###NNAR
nnar_model <- nnetar(train_data)
test(nnar_model$errors)

residuals_nnar <- residuals(nnar_model)
par(mfrow = c(2, 2))
#plot(residuals_nnar, main = "Time Plot of Residuals (NNAR)", ylab = "Residuals", xlab = "Time", col = "blue", type = "l")
#acf(residuals_nnar, main = "ACF of Residuals (NNAR)")
#pacf(residuals_nnar, main = "PACF of Residuals (NNAR)")
qqnorm(residuals_nnar, main = "Normal Q-Q Plot (NNAR)")
qqline(residuals_nnar, col = "red")
checkresiduals(nnar_model)
par(mfrow = c(1, 1))



# Decompose the time series using STL (Seasonal-Trend decomposition using LOESS)
decomp <- stl(D_ts, s.window = "periodic")

# Convert the decomposed components to a data frame for ggplot
decomp_df <- data.frame(
  Date = seq(as.Date("1981-01-01"), by = "day", length.out = length(D_ts)),
  Original = as.numeric(D_ts),
  Seasonal = as.numeric(decomp$time.series[, "seasonal"]),
  Trend = as.numeric(decomp$time.series[, "trend"]),
  Random = as.numeric(decomp$time.series[, "remainder"])
)

# Transform the data into a long format for ggplot
decomp_long <- decomp_df %>%
  pivot_longer(cols = -Date, names_to = "Component", values_to = "Value")

# Plot the components using ggplot
ggplot(decomp_long, aes(x = Date, y = Value, color = Component)) +
  geom_line() +
  facet_wrap(~ Component, scales = "free_y", ncol = 1) +
  labs(
    #title = "Time Series Decomposition of Thunderstorm Data for Sitakunda",
    x = "Date",
    y = "Value"
  ) +
  theme_minimal() +
  theme(legend.position = "none") +
  scale_color_manual(values = c("Original" = "blue", "Seasonal" = "purple", "Trend" = "green", "Random" = "orange"))





# Convert the cleaned time series to a data frame for plotting
data_df <- data.frame(
  Date = seq(as.Date("1981-01-01"), by = "day", length.out = length(D_ts)),
  Thunderstorms = as.numeric(D_ts)
)

# Calculate rolling averages for trend visualization (7-day, monthly)
data_df <- data_df %>%
  mutate(
    Weekly_Avg = rollmean(Thunderstorms, k = 7, fill = NA, align = "center"),
    Monthly_Avg = rollmean(Thunderstorms, k = 30, fill = NA, align = "center")
  )

# Plotting

ggplot(data_df, aes(x = Date)) +
  geom_line(aes(y = Thunderstorms, color = "Original Data"), alpha = 0.6) +
  geom_line(aes(y = Weekly_Avg, color = "7-Day Average"), size = 1) +
  geom_line(aes(y = Monthly_Avg, color = "30-Day Average"), size = 1) +
  labs(
    # title = "Temporal Trends in Thunderstorm Data",
    x = "Date",
    y = "Number of Thunderstorms"
  ) +
  scale_color_manual(
    name = "Legend",
    values = c("Original Data" = "blue", "7-Day Average" = "green", "30-Day Average" = "red")
  ) +
  theme_minimal() +
  theme(
    legend.position = "top",
    panel.grid = element_blank(),       # removes all grid lines
    panel.background = element_rect(fill = "white", color = NA),  # white panel background
    plot.background = element_rect(fill = "white", color = NA)    # white plot background
  )


### for day
# Convert D_ts to a data frame
D_df <- data.frame(
  Date = seq.Date(as.Date("1981-01-01"), by = "day", length.out = length(D_ts)),
  Thunderstorms = as.numeric(D_ts)
)

# Extract month information for grouping
D_df$Month <- month(D_df$Date, label = TRUE)

# Plot boxplot by month with color
ggplot(D_df, aes(x = Month, y = Thunderstorms, fill = Month)) +
  geom_boxplot(outlier.color = "red", outlier.shape = 16, outlier.size = 2) +
  labs(
    #title = "Monthly Distribution of Thunderstorms (1981-2023)",
    x = "Months",
    y = "Number of Thunderstorms"
  ) +
  scale_fill_brewer(palette = "Set3") +  # Use a colorful palette
  theme_minimal() +
  theme(
  legend.position = "top",
  panel.grid = element_blank(),       # removes all grid lines
  panel.background = element_rect(fill = "white", color = NA),  # white panel background
  plot.background = element_rect(fill = "white", color = NA)    # white plot background
)






# Convert D_ts to a data frame
D_df <- data.frame(
  Date = seq.Date(as.Date("1981-01-01"), by = "day", length.out = length(D_ts)),
  Thunderstorms = as.numeric(D_ts)
)

# Extract year information for grouping
D_df$Year <- as.factor(format(D_df$Date, "%Y"))

# Plot boxplot by year with distinct colors
ggplot(D_df, aes(x = Year, y = Thunderstorms, fill = Year)) +
  geom_boxplot(outlier.color = "red", outlier.shape = 16, outlier.size = 2) +
  labs(
    #title = "Yearly Distribution of Thunderstorms (1981-2023)",
    x = "Year",
    y = "Number of Thunderstorms"
  ) +
  scale_fill_manual(values = rainbow(length(unique(D_df$Year)))) +  # Distinct colors for each year
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5, size = 7),  # Adjust x-axis text for readability
    legend.position = "none",
    panel.grid = element_blank(),       # removes all grid lines
    panel.background = element_rect(fill = "white", color = NA),  # white panel background
    plot.background = element_rect(fill = "white", color = NA)    # white plot background
  )






# Plot the main time series with ggplot
autoplot(D_ts, color = "orange") +
  labs(
    # title = "Thunderstorms Over Time",
    x = "Year",
    y = "Number of Thunderstorms"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    panel.grid = element_blank(),       # removes all grid lines
    panel.background = element_rect(fill = "white", color = NA),  # white panel background
    plot.background = element_rect(fill = "white", color = NA)  
  )


# Plot the seasonal subseries with ggseasonplot for colorful daily view
ggseasonplot(D_ts, year.labels = TRUE, year.labels.left = TRUE) +
  labs(
    #title = "Seasonal Plot: Thunderstorms by Daily",
    x = "Daily",
    y = "Number of Thunderstorms"
  ) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5),
        axis.text.x = element_text(angle = 180, hjust = 1, vjust = 0.5, size = 5), # Adjust x-axis text for readability
        panel.grid = element_blank(),       # removes all grid lines
        panel.background = element_rect(fill = "white", color = NA),  # white panel background
        plot.background = element_rect(fill = "white", color = NA) 
  )




ggseasonplot(D_ts, year.labels = TRUE, year.labels.left = TRUE, 
             col = rainbow(length(unique(cycle(D_ts)))), lwd = 1.2) +  # Different colors for each year
  labs(
    x = "Daily",
    y = "Number of Thunderstorms",
    color = "Year"  # Legend title
  ) +
  theme_classic() +  # White background
  theme(
    axis.text.x = element_text(angle = 180, hjust = 1, vjust = 0.5, size = 5),  # Adjust x-axis text
    panel.background = element_rect(fill = "white", color = NA),  # White panel background
    plot.background = element_rect(fill = "white", color = NA),  # White overall plot background
    legend.background = element_rect(fill = "white", color = NA),  # White legend background
    legend.key = element_rect(fill = "white", color = NA),  # White legend key background
    legend.position = "top",  # Move legend to the top
    plot.title = element_blank()  # Remove plot title
  ) +
  scale_color_manual(name = "Year", values = rainbow(length(unique(cycle(D_ts)))))  # Add legend with colors











# Split into train and test sets (70% training, 30% testing)
total_length <- length(D_ts)
train_length <- floor(total_length * 0.7)  # 70% of the data

# Training data: from start to the 70% point
train_data <- ts(D_ts[1:train_length], frequency = 365, start = c(1981,1))

# Test data: from the 70% point to the end
test_data <- ts(D_ts[(train_length + 1):total_length], frequency = 365,
                start = c(1981 + floor(train_length / 365), (train_length %% 365)/365 + 1))




# Define the start date for the data (assuming daily data starts from "1981-01-01")
start_date <- as.Date("1981-01-01")

# Convert training data to a data frame for ggplot
train_df <- data.frame(
  Date = start_date + seq(0, length(train_data) - 1),
  Thunderstorms = as.numeric(train_data),
  Set = "Training"
)

# Plot using ggplot2
ggplot(train_df, aes(x = Date, y = Thunderstorms)) +
  geom_line(color = "blue", size = 1) +
  labs(
    title = "Training Data: Thunderstorms Over Time",
    x = "Year",
    y = "Number of Thunderstorms"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )


# Convert test data to a data frame for ggplot
test_df <- data.frame(
  Date = start_date + length(train_data) + seq(0, length(test_data) - 1),
  Thunderstorms = as.numeric(test_data),
  Set = "Testing"
)

# Plot using ggplot2
ggplot(test_df, aes(x = Date, y = Thunderstorms)) +
  geom_line(color = "red", size = 1) +
  labs(
    title = "Test Data: Thunderstorms Over Time",
    x = "Year",
    y = "Number of Thunderstorms"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1)
  )



# Combine both datasets for plotting
combined_df <- rbind(train_df, test_df)

# Plot using ggplot2 with different colors for training and testing sets
ggplot(combined_df, aes(x = Date, y = Thunderstorms, color = Set)) +
  geom_line(size = 1) +
  labs(
    # title = "Thunderstorms Over Time",
    x = "Year",
    y = "Number of Thunderstorms"
  ) +
  scale_color_manual(values = c("Training" = "pink", "Testing" = "purple")) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5),
    legend.title = element_blank(),
    panel.grid = element_blank(),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA)
  )







# Define the number of forecast steps
k <- length(test_data)
#k=4712
# Forecasting models
ETS <- forecast(ets(train_data), h=k)
ARIMA <- forecast(auto.arima(train_data), h=k)
STL_ETS <- forecast(stlm(train_data, method="ets"), h=k)
STL_ARIMA <- forecast(stlm(train_data, method="arima"), h=k)
NNAR <- forecast(nnetar(train_data), h=k)
TBATS <- forecast(tbats(train_data, biasadj=TRUE), h=k)
#file.choose()
LSTM=read.csv("H:\\thesis data\\sitakundalstm.csv")


# Prophet model
# Convert `train_data` to a data frame for Prophet with the correct date format
start_date <- as.Date("1981-01-01")
library(zoo)
# Replace with the actual start date of your data
train_df <- data.frame(
  ds = seq.Date(start_date, by = "day", length.out = length(train_data)),
  y = as.numeric(train_data)
)

#train_df <- data.frame(ds = as.Date(time(train_data)), y = as.numeric(train_data))
m <- prophet(train_df)
future <- make_future_dataframe(m, periods = k, freq = "day")
prophet_forecast <- predict(m, future)
Prophet <- ts(prophet_forecast$yhat[(length(train_data)+1):nrow(future)], start=end(train_data)[1] + 1/365, frequency=365)

# GARCH model
spec <- ugarchspec(variance.model = list(model = "sGARCH"),
                   mean.model = list(armaOrder = c(1,1)))
fit <- ugarchfit(spec, train_data)
GARCH <- ts(fitted(ugarchforecast(fit, n.ahead = k)), start=end(train_data)[1] + 1/365, frequency=365)

# SVM model
train_svm <- data.frame(y = as.numeric(train_data), x = as.numeric(time(train_data)))
svm_model <- svm(y ~ x, data = train_svm)
svm_forecast <- predict(svm_model, newdata = data.frame(x = as.numeric(time(test_data))))
SVM <- ts(svm_forecast, start=end(train_data)[1] + 1/365, frequency=365)

# Set the common start and end points based on `train_data`
forecast_start <- end(train_data)[1] + 1/365
forecast_frequency <- 365
forecast_length <- k  # same as length of test_data




# Ensure all forecasts have the same `ts` format
ETS_ts <- ts(ETS[["mean"]], start = forecast_start, frequency = forecast_frequency)
ARIMA_ts <- ts(ARIMA[["mean"]], start = forecast_start, frequency = forecast_frequency)
STL_ETS_ts <- ts(STL_ETS[["mean"]], start = forecast_start, frequency = forecast_frequency)
STL_ARIMA_ts <- ts(STL_ARIMA[["mean"]], start = forecast_start, frequency = forecast_frequency)
NNAR_ts <- ts(NNAR[["mean"]], start = forecast_start, frequency = forecast_frequency)
TBATS_ts <- ts(TBATS[["mean"]], start = forecast_start, frequency = forecast_frequency)
Prophet_ts <- ts(Prophet, start = forecast_start, frequency = forecast_frequency)
GARCH_ts <- ts(GARCH, start = forecast_start, frequency = forecast_frequency)
SVM_ts <- ts(SVM, start = forecast_start, frequency = forecast_frequency)
LSTM_ts=ts(LSTM , start = forecast_start, frequency = forecast_frequency)
# Combine all aligned forecasts into a single forecast
Combination <- ( GARCH_ts + SVM_ts + LSTM_ts ) / 3






# Calculate RMSE for each model
c(
  ETS = forecast::accuracy(ETS_ts, D_ts)["Test set", "RMSE"],
  ARIMA =forecast:: accuracy(ARIMA_ts, D_ts)["Test set", "RMSE"],
  STL_ETS =forecast:: accuracy(STL_ETS_ts, D_ts)["Test set", "RMSE"],
  STL_ARIMA = forecast::accuracy(STL_ARIMA_ts, D_ts)["Test set", "RMSE"],
  NNAR = forecast::accuracy(NNAR_ts, D_ts)["Test set", "RMSE"],
  TBATS = forecast::accuracy(TBATS_ts, D_ts)["Test set", "RMSE"],
  Prophet =forecast:: accuracy(Prophet_ts, D_ts)["Test set", "RMSE"],
  GARCH = forecast::accuracy(GARCH_ts, D_ts)["Test set", "RMSE"],
  SVM = forecast::accuracy(SVM_ts, D_ts)["Test set", "RMSE"],
  LSTM = forecast::accuracy(LSTM_ts,D_ts)["Test set", "RMSE"],
  Combination = forecast::accuracy(Combination, D_ts)["Test set", "RMSE"]
)

#ETS         ARIMA         STL_ETS   STL_ARIMA        NNAR       TBATS 
#1.389842    1.382393    1.400244    1.386765    2.202423    1.358692 
#Prophet       GARCH         SVM        LSTM   Combination 
#1.347642    1.313764    1.355041    1.479379    1.343879 


# Calculate MSE for each model
c(
  ETS = forecast::accuracy(ETS_ts, D_ts)["Test set", "MSE"],
  ARIMA =forecast:: accuracy(ARIMA_ts, D_ts)["Test set", "MSE"],
  STL_ETS =forecast:: accuracy(STL_ETS_ts, D_ts)["Test set", "MSE"],
  STL_ARIMA = forecast::accuracy(STL_ARIMA_ts, D_ts)["Test set", "MSE"],
  NNAR = forecast::accuracy(NNAR_ts, D_ts)["Test set", "MSE"],
  TBATS = forecast::accuracy(TBATS_ts, D_ts)["Test set", "MSE"],
  Prophet =forecast:: accuracy(Prophet_ts, D_ts)["Test set", "MSE"],
  GARCH = forecast::accuracy(GARCH_ts, D_ts)["Test set", "MSE"],
  SVM = forecast::accuracy(SVM_ts, D_ts)["Test set", "MSE"],
  LSTM = forecast::accuracy(LSTM_ts,D_ts)["Test set", "MSE"],
  Combination = forecast::accuracy(Combination, D_ts)["Test set", "MSE"]
)

#subscript out of bounds







# Calculate MAE for each model
c(
  ETS = forecast::accuracy(ETS_ts, D_ts)["Test set", "MAE"],
  ARIMA =forecast:: accuracy(ARIMA_ts, D_ts)["Test set", "MAE"],
  STL_ETS =forecast:: accuracy(STL_ETS_ts, D_ts)["Test set", "MAE"],
  STL_ARIMA = forecast::accuracy(STL_ARIMA_ts, D_ts)["Test set", "MAE"],
  NNAR = forecast::accuracy(NNAR_ts, D_ts)["Test set", "MAE"],
  TBATS = forecast::accuracy(TBATS_ts, D_ts)["Test set", "MAE"],
  Prophet =forecast:: accuracy(Prophet_ts, D_ts)["Test set", "MAE"],
  GARCH = forecast::accuracy(GARCH_ts, D_ts)["Test set", "MAE"],
  SVM = forecast::accuracy(SVM_ts, D_ts)["Test set", "MAE"],
  LSTM = forecast::accuracy(LSTM_ts, D_ts)["Test set", "MAE"],
  Combination = forecast::accuracy(Combination, D_ts)["Test set", "MAE"]
)


#ETS       ARIMA         STL_ETS    STL_ARIMA        NNAR       TBATS 
#0.4537371   0.4698140   0.6945806   0.7188703   2.0904311   0.7400718 
#Prophet       GARCH         SVM        LSTM   Combination 
#0.6783043   0.7355260   0.5371581   0.8064372   0.6838758  






# Calculate MAPE for each model
c(
  ETS = forecast::accuracy(ETS_ts, D_ts)["Test set", "MAPE"],
  ARIMA =forecast:: accuracy(ARIMA_ts, D_ts)["Test set", "MAPE"],
  STL_ETS =forecast:: accuracy(STL_ETS_ts, D_ts)["Test set", "MAPE"],
  STL_ARIMA = forecast::accuracy(STL_ARIMA_ts, D_ts)["Test set", "MAPE"],
  NNAR = forecast::accuracy(NNAR_ts, D_ts)["Test set", "MAPE"],
  TBATS = forecast::accuracy(TBATS_ts, D_ts)["Test set", "MAPE"],
  Prophet =forecast:: accuracy(Prophet_ts, D_ts)["Test set", "MAPE"],
  GARCH = forecast::accuracy(GARCH_ts, D_ts)["Test set", "MAPE"],
  SVM = forecast::accuracy(SVM_ts, D_ts)["Test set", "MAPE"],
  LSTM = forecast::accuracy(LSTM_ts, D_ts)["Test set", "MAPE"],
  Combination = forecast::accuracy(Combination, D_ts)["Test set", "MAPE"]
)


#ETS       ARIMA     STL_ETS   STL_ARIMA        NNAR       TBATS     Prophet 
#Inf         Inf         Inf         Inf         Inf         Inf         Inf 
#GARCH      SVM        LSTM    Combination 
#Inf         Inf         Inf         Inf









4712-365
DD= 1/(4712-365)*(sum(abs(test_data[366:4712]-test_data[1:4347])))
ETS_mase=(1/4712)* sum(abs(test_data[1:4712] -ETS_ts[1:4712])/DD)
ARIMA_mase=(1/4712)* sum(abs(test_data[1:4712] -ARIMA_ts[1:4712])/DD)
STL_ETS_mase=(1/4712)* sum(abs(test_data[1:4712] -STL_ETS_ts[1:4712])/DD)
STL_ARIMA_mase=(1/4712)* sum(abs(test_data[1:4712] -STL_ARIMA_ts[1:4712])/DD)
NNAR_mase=(1/4712)* sum(abs(test_data[1:4712] -NNAR_ts[1:4712])/DD)
TBATS_mase=(1/4712)* sum(abs(test_data[1:4712] -TBATS_ts[1:4712])/DD)
Prophet_mase=(1/4712)* sum(abs(test_data[1:4712] -Prophet_ts[1:4712])/DD)
GARCH_mase=(1/4712)* sum(abs(test_data[1:4712] -GARCH_ts[1:4712])/DD)
SVM_mase=(1/4712)* sum(abs(test_data[1:4712] -SVM_ts[1:4712])/DD)
LSTM_mase=(1/4712)* sum(abs(test_data[1:4712] -LSTM_ts[1:4712])/DD)
Combination_mase=(1/4712)* sum(abs(test_data[1:4712] -Combination[1:4712])/DD)



forecast::accuracy(ETS_ts, D_ts)["Test set", ]
forecast::accuracy(ARIMA_ts, D_ts)["Test set", ]
forecast::accuracy(STL_ETS_ts, D_ts)["Test set", ]
forecast::accuracy(STL_ARIMA_ts, D_ts)["Test set", ]
forecast::accuracy(NNAR_ts, D_ts)["Test set", ]
forecast::accuracy(TBATS_ts, D_ts)["Test set", ]
forecast::accuracy(Prophet_ts, D_ts)["Test set", ]
forecast::accuracy(GARCH_ts, D_ts)["Test set", ]
forecast::accuracy(SVM_ts, D_ts)["Test set", ]
forecast::accuracy(LSTM_ts, D_ts)["Test set", ]
forecast::accuracy(Combination, D_ts)["Test set", ]




# Plotting the combined forecast
library(ggplot2)
autoplot(D_ts) +
  #autolayer(ETS_ts, series="ETS", PI=FALSE) +
  #autolayer(ARIMA_ts, series="ARIMA", PI=FALSE) +
  #autolayer(STL_ETS_ts, series="STL_ETS") +
  #autolayer(STL_ARIMA_ts, series="STL_ARIMA") +
  #autolayer(NNAR_ts, series="NNAR") +
  #autolayer(TBATS_ts, series="TBATS") +
  #autolayer(Prophet_ts, series="Prophet") +
  autolayer(GARCH_ts, series="GARCH") +
  autolayer(SVM_ts, series="SVM") +
  autolayer(LSTM_ts, series="LSTM") +
  autolayer(Combination, series="Combination") +
  xlab("Year") + ylab("Daily total no. of Thunderstorms")

autoplot(D_ts) +
  autolayer(GARCH_ts, series = "GARCH") +
  autolayer(SVM_ts, series = "SVM") +
  autolayer(LSTM_ts, series = "LSTM") +
  autolayer(Combination, series = "Combination") +
  xlab("Year") + 
  ylab("Daily total no. of Thunderstorms") +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),                             # remove gridlines
    panel.background = element_rect(fill = "white", color = NA),  # white panel background
    plot.background = element_rect(fill = "white", color = NA)    # white outer background
  )



#### forecast 2023, 2024, 2025, 2026

# GARCH model
spec <- ugarchspec(variance.model = list(model = "sGARCH"),
                   mean.model = list(armaOrder = c(1,1)))
fit <- ugarchfit(spec, D_ts)
GARCH <- ts(fitted(ugarchforecast(fit, n.ahead = k)), start=end(D_ts)[1] + 1/365, frequency=365)



# SVM model
train_svm <- data.frame(y = as.numeric(D_ts), x = as.numeric(time(D_ts)))
svm_model <- svm(y ~ x, data = train_svm)
svm_forecast <- predict(svm_model, newdata = data.frame(x = as.numeric(time(D_ts))))
SVM <- ts(svm_forecast, start=end(D_ts)[1] + 1/365, frequency=365)

forecast_start <- end(D_ts)[1] + 1/365
LSTM=read.csv("H:\\thesis data\\lstm_sita.csv")

GARCH_ts <- ts(GARCH, start = forecast_start, frequency = forecast_frequency)
SVM_ts <- ts(SVM, start = forecast_start, frequency = forecast_frequency)
LSTM_ts=ts(LSTM , start = forecast_start, frequency = forecast_frequency)

Combination1 <- (LSTM_ts +  GARCH_ts + SVM_ts) / 3
M3=cbind(Combination1,GARCH_ts)
M3
write.csv(M3, file='M3.csv')






library(ggplot2)
library(forecast)

# Assuming the forecast data (GARCH_ts, Combination1, etc.) is already prepared
# Define the start and end of the forecast range
forecast_start <- 2026
forecast_end <- 2027

# Restrict the time series to the forecast range
GARCH_forecast <- window(GARCH_ts, start = forecast_start, end = forecast_end)
Combination_forecast <- window(Combination1, start = forecast_start, end = forecast_end)

# Plot only the forecast range
autoplot(Combination_forecast, series = "Combination") +
  autolayer(GARCH_forecast, series = "GARCH") +
  xlab("Year") +
  ylab("Daily Total No. of Thunderstorms") +
  #ggtitle("Forecast of Thunderstorms (2024-2027)") +
  scale_color_manual(values = c("Combination" = "red", "GARCH" = "blue")) +
  theme_minimal()+
  theme(
    panel.grid = element_blank(),                             # remove gridlines
    panel.background = element_rect(fill = "white", color = NA),  # white plot area
    plot.background = element_rect(fill = "white", color = NA)    # white entire background
  )


library(ggplot2)
library(forecast)

# Forecast horizon: 2024–2027 (4 years daily)
k <- 4 * 365  

# Extend forecasts to full range
GARCH_forecast <- ugarchforecast(fit, n.ahead = k)
GARCH_values <- fitted(GARCH_forecast)

# Recalculate Combination forecast for full horizon
svm_forecast <- predict(svm_model,
                        newdata = data.frame(x = seq(max(time(D_ts)) + 1/365,
                                                     max(time(D_ts)) + k/365,
                                                     by = 1/365)))
SVM_ts <- ts(svm_forecast, start = 2024, frequency = 365)
LSTM <- read.csv("H:\\thesis data\\lstm_sita.csv")
LSTM_ts <- ts(LSTM, start = 2024, frequency = 365)
GARCH_ts <- ts(GARCH_values, start = 2024, frequency = 365)

Combination1 <- (LSTM_ts + GARCH_ts + SVM_ts) / 3

# Create date sequence for 2024–2027
dates <- seq(from = as.Date("2024-01-01"),
             to   = as.Date("2027-12-31"),
             by   = "day")

# Build final data frame with Date, Combination, GARCH
M3 <- data.frame(Date = dates,
                 Combination = as.numeric(Combination1[1:length(dates)]),
                 GARCH = as.numeric(GARCH_ts[1:length(dates)]))

# Save as Excel-friendly CSV
write.csv(M3, file = "M3.csv", row.names = FALSE)

# Plot forecasts for 2024–2027
autoplot(Combination1, series = "Combination") +
  autolayer(GARCH_ts, series = "GARCH") +
  xlab("Year") +
  ylab("Daily Total No. of Thunderstorms") +
  scale_color_manual(values = c("Combination" = "red", "GARCH" = "blue")) +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA)
  )




