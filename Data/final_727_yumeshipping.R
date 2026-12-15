library(tidytext)
library(httr2)
library(jsonlite)
library(RedditExtractoR)
library(rlang)
library(purrr)
library(tibble)
library(dplyr)
library(stringr)
library(SnowballC)
library(quanteda)
library(ggplot2)

## Develop Reddit API & extract data
# Convert Start Date: July 1, 2026 00:00:00 UTC
start_time <- as.numeric(as.POSIXct("2026-07-01 00:00:00", tz = "UTC"))
print(start_time)
# Output: 1782864000

# Convert End Date: November 1, 2026 23:59:59 UTC
end_time <- as.numeric(as.POSIXct("2026-11-01 23:59:59", tz = "UTC"))
print(end_time)
# Output: 1793577599

subreddits <- c("yumeshipping")
search_terms <- c("ace", "asexual", "obsession", "obsess", "obsessive", "parasocial", "real", "stigma", "stereotype", "not normal", "normal", "mentally ill", "perfect", "never", "betray", "leave", "breakup")

queries <- tidyr::expand_grid(
  subreddit = subreddits,
  search_term = search_terms
)

empty_comments <- tibble(
  id = character(),
  subreddit = character(),
  search_term = character(),
  author = character(),
  created_utc = double(),
  score = integer(),
  body_raw = character(),
  body_clean = character()
)

get_comments <- function(subreddit, search_term) {
  Sys.sleep(5)
  response <- request("https://api.pullpush.io/reddit/comment/search") %>%
    req_url_query(
      q = search_term,
      subreddit = subreddit,
      sort = "desc",
      size = 50,
      after = start_time,
      before = end_time
    ) %>%
    req_throttle(capacity = 1, fill_time_s = 3) %>%
    req_retry(max_tries = 5) %>%
    req_perform()
  
  comments <- resp_body_json(response)$data
  
  if (length(comments) == 0) {
    return(empty_comments)
  }
  
  map_dfr(comments, function(x) {
    body <- x$body %||% NA_character_
    
    tibble(
      id = x$id %||% NA_character_,
      subreddit = subreddit,
      search_term = search_term,
      created_utc = x$created_utc %||% NA_real_,
      score = x$score %||% NA_integer_,
      body = body
    )
  })
}

df_comments <- purrr::pmap_dfr(queries, get_comments)
write.csv(df_comments, "reddit_comments.csv", row.names = FALSE, na = "")

cat("Saved comments:", nrow(df_comments), "\n")
dplyr::glimpse(df_comments)
head(df_comments)

df_comments


## Clean pulled data
## Remove link stuff, removed/deleted, spoilers, etc.
clean_reddit_text <- function(text) {
  text %>%
    str_replace_all(
      c(
        "&amp;"  = "&",
        "&lt;"   = "<",
        "&gt;"   = ">",
        "&quot;" = "\"",
        "&#39;"  = "'",
        "&nbsp;" = " "
      )
    ) %>%
    str_replace_all("\\[([^\\]]+)\\]\\([^\\)]+\\)", "\\1") %>%
    str_remove_all("https?://\\S+|www\\.\\S+") %>%
    str_replace_all(">!([\\s\\S]*?)!<", "\\1") %>%
    str_remove_all("(?m)^\\s*>+\\s?") %>%
    str_remove_all("(?m)^\\s*#{1,6}\\s+") %>%
    str_replace_all("\\*\\*([^*]+)\\*\\*", "\\1") %>%
    str_replace_all("~~([^~]+)~~", "\\1") %>%
    str_squish()
}

df_comments_clean <- df_comments %>%
  rename(body_raw = body) %>%
  filter(
    !is.na(body_raw),
    !str_to_lower(str_trim(body_raw)) %in%
      c("[deleted]", "[removed]", "")
  ) %>%
  mutate(
    body_clean = clean_reddit_text(body_raw),
    created_datetime = as.POSIXct(
      created_utc,
      origin = "1970-01-01",
      tz = "UTC"
    )
  ) %>%
  filter(body_clean != "") %>%
  distinct(id, search_term, .keep_all = TRUE)


## Tokenize and remove stop words and numbers (excluding negations)
## and make words all lowercase
stopwords_mc <- tidytext::stop_words %>%
  filter(!word %in% c("not", "no", "nor", "never")) %>%
  distinct(word)

df_comments_tok <- df_comments_clean %>%
  unnest_tokens(
    output = word,
    input = body_clean,
    drop = FALSE,
    to_lower = TRUE
  ) %>%
  anti_join(stopwords_mc, by = "word") %>%
  filter(!stringr::str_detect(word, "[0-9]"))

# Stemming
df_comments_tok <- df_comments_tok %>%
  mutate(
    stem = wordStem(word, language = "english")
  )


## LDA testing


comment_term_counts <- df_comments_tok %>%
  count(id, stem, name = "n")
dtmreddit <- comment_term_counts %>%
  cast_dtm(
    document = id,
    term = stem,
    value = n
  )

dtmreddit

## Starting with 5 topics since we initially looked at 5 themes
lda_reddit <- topicmodels::LDA(
  dtmreddit,
  k = 5,
  method = "Gibbs",
  control = list(
    seed = 1234,
    burnin = 1000,
    iter = 2000,
    thin = 100
  )
)
topicmodels::terms(lda_reddit, 10)


## Calculate divergence and perplexity to determine appropriate k = value
set.seed(1234)
train_ids <- sample(
  seq_len(nrow(dtmreddit)),
  size = floor(0.8 * nrow(dtmreddit))
)

train_dtm <- dtmreddit[train_ids, ]
test_dtm <- dtmreddit[-train_ids, ]

keep_terms <- slam::col_sums(train_dtm) > 0

train_dtm <- train_dtm[, keep_terms]
test_dtm <- test_dtm[, keep_terms]

train_dtm <- train_dtm[slam::row_sums(train_dtm) > 0, ]
test_dtm <- test_dtm[slam::row_sums(test_dtm) > 0, ]

stopifnot(
  nrow(train_dtm) > 0,
  nrow(test_dtm) > 0,
  ncol(train_dtm) > 0
)


## divergence
div_reddit <- function(model) {
  beta <- topicmodels::posterior(model)$terms
  pairs <- combn(seq_len(nrow(beta)), 2)
  
  kl <- function(p, q) {
    keep <- p > 0
    sum(p[keep] * log(p[keep] / q[keep]))
  }
  
  scores <- apply(pairs, 2, function(pair) {
    p <- beta[pair[1], ]
    q <- beta[pair[2], ]
    m <- (p + q) / 2
    
    (kl(p, m) + kl(q, m)) / 2
  })
  
  mean(scores)
}

k_values <- 2:8
divresults <- data.frame(
  k = k_values,
  perplexity = NA_real_,
  divergence = NA_real_
)
models <- vector("list", length(k_values))

for (i in seq_along(k_values)) {
  model <- topicmodels::LDA(
    train_dtm,
    k = k_values[i],
    method = "Gibbs",
    control = list(
      seed = 1234,
      burnin = 1000,
      iter = 2000,
      thin = 100
    )
  )
  
  models[[i]] <- model
  
  divresults$perplexity[i] <- topicmodels::perplexity(
    model,
    newdata = test_dtm
  )
  divresults$divergence[i] <- div_reddit(model)
}

print(divresults)

## It appears that k = 7 seems to be the most appropriate with the lowest
## perplexity 1060.333 and a high divergence 0.474.

## Plot divergence and perplexity
perp_plot <- ggplot(divresults, aes(x = k, y = perplexity)) +
  geom_line() +
  geom_point() +
  scale_x_continuous(breaks = k_values) +
  labs(
    x = "k",
    y = "Perplexity Score",
    title = "Perplexity Plot"
  )
perp_plot

div_plot <- ggplot(divresults, aes(x = k, y = divergence)) +
  geom_line() +
  geom_point() +
  scale_x_continuous(breaks = k_values) +
  labs(
    x = "k",
    y = "Mean Divergence",
    title = "Divergence Plot"
  )
div_plot

## Choosing k = 
lda_reddit_7 <- models[[which(k_values == 7)]]
topicmodels::terms(lda_reddit_7, 10)
lda_reddit_5 <- models[[which(k_values == 5)]]
topicmodels::terms(lda_reddit_5, 10)
lda_reddit_3 <- models[[which(k_values == 3)]]
topicmodels::terms(lda_reddit_3, 10)

## Gamma
comment_lookup <- df_comments_clean %>%
  distinct(id, .keep_all = TRUE) %>%
  select(id, body_clean)
## k = 3
rep_coms <- tidy(
  lda_reddit_3,
  matrix = "gamma"
) %>%
  left_join(
    comment_lookup,
    by = c("document" = "id")
  ) %>%
  arrange(topic, desc(gamma)) %>%
  select(topic, document, gamma, body_clean)

View(rep_coms)

## k = 7
rep_coms2 <- tidy(
  lda_reddit_7,
  matrix = "gamma"
) %>%
  left_join(
    comment_lookup,
    by = c("document" = "id")
  ) %>%
  arrange(topic, desc(gamma)) %>%
  select(topic, document, gamma, body_clean)

View(rep_coms2)

## k = 5
rep_coms3 <- tidy(
  lda_reddit_5,
  matrix = "gamma"
) %>%
  left_join(
    comment_lookup,
    by = c("document" = "id")
  ) %>%
  arrange(topic, desc(gamma)) %>%
  select(topic, document, gamma, body_clean)

View(rep_coms3)

## Going to choose k = 5; average divergence with lowest perplexity.
## Higher and more frequently higher gamma values as well.


## Make wordclouds
beta <- topicmodels::posterior(lda_reddit_3)$terms

topic_labels <- c(
  "Fictional Relationships, Fictophilic Paradox, and Social Perceptions",
  "Love, Obsession, and Behaviors",
  "Asexuality and Supernormal Stimuli"
)

set.seed(1234)

old_par <- par(no.readonly = TRUE)
par(mfrow = c(1, 3), mar = c(0, 0, 3, 0))

for (t in seq_len(nrow(beta))) {
  
  top_indices <- head(
    order(beta[t, ], decreasing = TRUE),
    50
  )
  
  wordcloud::wordcloud(
    words = colnames(beta)[top_indices],
    freq = beta[t, top_indices],
    min.freq = 0,
    max.words = 50,
    random.order = FALSE,
    rot.per = 0,
    scale = c(3, 0.7),
    colors = c("#3FE8BE", "#E8B94F", "#FF7DBF","#00324C")
  )
  
  title(main = paste("Topic", t), line = 1)
}
par(old_par)

## Frequency distribution
model_terms <- colnames(
  topicmodels::posterior(lda_reddit_3)$terms
)
all_dtm <- dtmreddit[, model_terms]
has_words <- slam::row_sums(all_dtm) > 0
all_dtm <- all_dtm[has_words, ]

all_gamma <- topicmodels::posterior(
  lda_reddit_3,
  newdata = all_dtm
)$topics

comments_allfreq <- tibble(
  document = rownames(all_gamma),
  topic = max.col(all_gamma, ties.method = "first")
)

topic_distribution_all <- comments_allfreq %>%
  count(topic, name = "n_comments") %>%
  tidyr::complete(
    topic = 1:3,
    fill = list(n_comments = 0)
  ) %>%
  mutate(
    percent = 100 * n_comments / sum(n_comments),
    topic_label = factor(
      paste("Topic", topic),
      levels = c("Topic 1", "Topic 2", "Topic 3")
    )
  )

freqplot <- ggplot(
  topic_distribution_all,
  aes(x = topic_label, y = n_comments)
) +
  geom_col(aes(fill = topic_label), width = 0.65)+
  scale_fill_manual(
    values = c(
      "Topic 1" = "#CDB4DA",
      "Topic 2" = "#FFAFCC",
      "Topic 3" = "#A2D2FF"
    )
  ) +
  geom_text(
    aes(
      label = paste0(
        n_comments, " (", round(percent, 1), "%)"
      )
    ),
    vjust = -0.4
  ) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.12))
  ) +
  labs(
    title = "Distribution of Comments Across Topics",
    subtitle = "Each comment assigned to its highest-probability topic",
    x = "Topic",
    y = "Comment/Post Frequency",
    caption = paste(
      paste0("Topic ", 1:3, ": ", topic_labels),
      collapse = "\n"
    )
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave(
  filename = "topic_distribution.png",
  plot = freqplot,
  width = 9,
  height = 6,
  units = "in",
  dpi = 300,
  bg = "white"
)
