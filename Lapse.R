lapse_raw <- read.csv('lapse_data.csv')
lapse <- read.csv('lapse_data_clean.csv')
head(lapse_raw)
summary(lapse_raw)
dim(lapse_raw)
str(lapse_raw)

km_fit <- survfit(Surv(PolicyDuration, Lapsed) ~ 1, data = lapse_raw)
ggsurvplot(km_fit, data = lapse_raw, 
           xlab = "Policy Duration (Years)",
           ylab = "Survival Probability",
           title = "Overall Lapse Survival Curve")

km_policy <- survfit(Surv(PolicyDuration, Lapsed) ~ PolicyType, data = lapse_raw)
ggsurvplot(km_fit, data = lapse_raw, 
           xlab = "Policy Duration (Years)",
           ylab = "Survival Probability",
           title = "Overall Lapse Survival Curve")

km_smoker <- survfit(Surv(PolicyDuration, Lapsed) ~ Smoker, data = lapse_raw)
ggsurvplot(km_fit, data = lapse_raw, 
           xlab = "Policy Duration (Years)",
           ylab = "Survival Probability",
           title = "Overall Lapse Survival Curve")

km_marital <- survfit(Surv(PolicyDuration, Lapsed) ~ MaritalStatus, data = lapse_raw)
ggsurvplot(km_marital, data = lapse_raw,
           xlab = "Policy Duration (Years)",
           ylab = "Survival Probability",
           title = "Lapse Survival Curve by Marital Status")

km_gender <- survfit(Surv(PolicyDuration, Lapsed) ~ Gender, data = lapse_raw)
ggsurvplot(km_gender, data = lapse_raw,
           xlab = "Policy Duration (Years)",
           ylab = "Survival Probability",
           title = "Lapse Survival Curve by Gender")

policydur_summary <- lapse_raw %>%
  group_by(PolicyDuration) %>%
  summarise(lapse_rate = mean(Lapsed))

ggplot(policydur_summary, aes(x= PolicyDuration, y = lapse_rate)) + geom_col()

cox_model <- coxph(Surv(PolicyDuration, Lapsed) ~ Age + AnnualPremium + 
                     SumAssured + Gender + MaritalStatus + Smoker + PolicyType,
                   data = lapse_raw)
summary(cox_model)

lapse_raw$cox_pred <- predict(cox_model, type = "risk")
write.csv(lapse_raw, "lapse_with_cox_preds.csv", row.names = FALSE)
