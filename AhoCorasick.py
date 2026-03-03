from collections import deque

class TrieNode: 
    def __init__(self):
        self.children = {}
        self.fail = None 
        self.outputs = []
        
class AhoCorasick: 
    def __init__(self):
        self.root = TrieNode()
        
    def add_keyword(self, word, topic_votes):
        current_node = self.root
        
        for char in word:
            if char not in current_node.children:
                current_node.children[char] = TrieNode()
            current_node = current_node.children[char]
            
        current_node.outputs.append((word, topic_votes))
        
    def build_failure_links(self):
        queue = deque()
        
        for char, child_node in self.root.children.items(): 
            child_node.fail = self.root
            queue.append(child_node)
            
        while queue: 
            current_node = queue.popleft()

            for char, child_node in current_node.children.items():
                
                queue.append(child_node)
                fallback_node = current_node.fail
                
                while fallback_node is not None and char not in fallback_node.children:
                    fallback_node = fallback_node.fail
                
                if fallback_node is None:
                    child_node.fail = self.root
                else:
                    child_node.fail = fallback_node.children[char]
                    child_node.outputs.extend(child_node.fail.outputs)
                    
    def search_and_score(self, text):
        current_node = self.root 
        id_scores = {}
        
        for i, char in enumerate(text):
            while current_node is not None and char not in current_node.children:
                current_node = current_node.fail
                    
            if current_node is None:
                current_node = self.root
            else:
                current_node = current_node.children[char]
                
                if current_node.outputs:
                    for word, topic_votes in current_node.outputs:
                        
                        for topic_id, score in topic_votes.items():
                            id_scores[topic_id] = id_scores.get(topic_id, 0) + int(score)
                            
        if id_scores:
            winning_id = max(id_scores, key=id_scores.get)
            return winning_id, id_scores[winning_id], id_scores
            
        return "Unknown", 0, {}