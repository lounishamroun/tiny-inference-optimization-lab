""" Glossary 
Decoder (GPT STYLE)
    Shapes:
        n_layers = 12 : Number of transformer blocks.
        d_model = 768 : Correponds to the length of our embeddings.
        n_heads = 12
        head_dim = 64
        batch_size = 1
        seq_length = 5 : Number of tokens extracted from the sequence 
        context_length = 1024
        vocab_size = 50257
    Euristics:
        dropout probability = 0.1
"""

import torch
from torch import nn
import math

#TO DO replace prints with debug

class CausalSelfAttention(nn.Module):
    def __init__(self,d_model,n_heads,head_dim,kv_cache_enabled:bool):
        super().__init__()
        self.n_heads=n_heads
        self.kv_cache_enabled=kv_cache_enabled
        self.head_dim=head_dim
        self.d_model=d_model
        self.kv_cache={}

        self.qkv_proj=nn.Linear(in_features=self.d_model,out_features=3*self.d_model)

        """Final QKV projection"""
        self.final_projection=nn.Linear(in_features=self.d_model,out_features=self.d_model)

    def clear_cache(self):
        self.kv_cache={}
        
    def _qkv_projection_helper(self,embeddings,batch_size,seq_length):
        """ 
        Input: Embeddings | Batch size | Sequence length
        Output: Q,K,V matrices
        [
            Q shaped [B, T, H, Dh],
            K shaped [B, T, H, Dh],
            V shaped [B, T, H, Dh],
        ]
        """
        
        """ Unified projection """
        if self.kv_cache_enabled==True:
            #print("in cache mode")
            
            if len(self.kv_cache)>0:
                embeddings=embeddings[:,-1:,:] #taking the latest embedding | shape: [B,d_model]
                """ASSERTIONS DECODE INPUT SHAPE => [B,1,d_model]"""
                assert embeddings.shape[0]==batch_size
                assert embeddings.shape[1]==1
                assert embeddings.shape[2]==self.d_model
                self.kv_cache["decode"]=True
            else:
                self.kv_cache["decode"]=False
    
        qkv=self.qkv_proj(embeddings)  #[batch_size,seq_length,d_model] @ [d_model,3*d_model] => Each token has it's QKV weighted matrices.
        
        #print(f'qkv shape: {qkv.shape} reshape to B,T,3,d_model')
        #print(f'seq len:{seq_length}')

        if self.kv_cache_enabled==True:
            #print("in cache mode")
            if self.kv_cache["decode"]==True:
                qkv=torch.reshape(qkv, (batch_size,1,3,self.d_model))
            else:                   
                qkv=torch.reshape(qkv, (batch_size,seq_length,3,self.d_model))
        else:
            qkv=torch.reshape(qkv, (batch_size,seq_length,3,self.d_model))
        #e.g: torch.Size([1, 7, 3 , 768]) for a sequence containing 7 tokens with merged model dimension (3 used to facilitate Q,K,V split).
        """ Q,K,V projections """
        
        K,V=qkv[:,:,1,:],qkv[:,:,2,:]
        
        if self.kv_cache_enabled==True:
            #print("in cache mode")
            if self.kv_cache["decode"]==True:
                Q=qkv[:,-1:,0,:]
                #print(f"Q shape after taking last logit:{Q.shape}")
            else:
                Q=qkv[:,:,0,:]
        else:
            Q=qkv[:,:,0,:]
            
        
        
        """HANDLING CACHE""" 
        if self.kv_cache_enabled==True:
            #print("in cache mode")
            if self.kv_cache["decode"]==True:
                #print(f"Q shape is :{Q.shape}")
                loaded_k_cache,loaded_v_cache=self.kv_cache["k"],self.kv_cache["v"]
                #print(f'K shape:{K.shape} vs loaded k shape: {loaded_k_cache.shape}')
                K=torch.cat((loaded_k_cache,K),dim=1)
                V=torch.cat((loaded_v_cache,V),dim=1) 
                
                assert K.shape==V.shape
                assert K.shape[1]==1+loaded_k_cache.shape[1], f"K shape is {K.shape[1]} | Expected shape to be: {1+loaded_k_cache.shape[1]}"
            # Let t being the entire generated sequence [B, H, t-1, t-1] 
            # [B, H, t-1 + T=1, t-1 + T=1]
            self.kv_cache["k"],self.kv_cache["v"]=K,V
            
        proj_reshape=[]
        
        """ Assertions """
        assert self.n_heads*self.head_dim==self.d_model,f"Can't reshape model dimension, model dimension = {self.n_heads*self.head_dim} => n_head x head_dim must be equal to d_model"
        
        if self.kv_cache_enabled==True:
            #print("in cache mode")
            if self.kv_cache["decode"]==True:
                multi_head_Q=torch.reshape(Q,(batch_size,1,self.n_heads,self.head_dim))
                proj_reshape.append(multi_head_Q) 
                #print("decode mode on")
            else:
                multi_head_Q=torch.reshape(Q,(batch_size,seq_length,self.n_heads,self.head_dim))
                proj_reshape.append(multi_head_Q) 
        else:
            multi_head_Q=torch.reshape(Q,(batch_size,seq_length,self.n_heads,self.head_dim))
            proj_reshape.append(multi_head_Q) 
        
        #print(f"seq should be 5 and its : {seq_length}")
        multi_head_K=torch.reshape(K,(batch_size,seq_length,self.n_heads,self.head_dim))
        proj_reshape.append(multi_head_K) 
        multi_head_V=torch.reshape(V,(batch_size,seq_length,self.n_heads,self.head_dim))
        proj_reshape.append(multi_head_V)

        assert len(proj_reshape)==3, f"Tuple must contain 3 tensors not {len(proj_reshape)}"
        assert id(multi_head_Q)==id(proj_reshape[0])
        assert id(multi_head_K)==id(proj_reshape[1])
        assert id(multi_head_V)==id(proj_reshape[2])
        
                
        return proj_reshape #Per proj multi-heads  
    
    
    def _causal_attention_helper(self,multi_head_proj,batch_size,seq_length):
        """
        INPUT : List containing Q,K,V projection of shape => [ [B, T, H, Dh], [B, T, H, Dh], [B, T, H, Dh] ]
        OUTPUT : Attention matrix of shape => [B, T, D]
        """
        
        m = nn.Softmax(dim=-1)
        mh_Q,mh_K,mh_V = multi_head_proj

        # Q, K, V initially: [B, T, H, Dh]
        # Move to attention-friendly layout.
        mh_Q = torch.movedim(mh_Q, (1, 2), (2, 1))  # [B, H, T, Dh]
        mh_K = torch.movedim(mh_K, (1, 2), (2, 1))  # [B, H, T, Dh]
        mh_V = torch.movedim(mh_V, (1, 2), (2, 1))  # [B, H, T, Dh]


        """ Multi-Head Assertions """
        if self.kv_cache_enabled==True:
            if self.kv_cache["decode"]==True:
                assert mh_Q.shape == torch.Size([batch_size, self.n_heads, 1, self.head_dim])
            else:
                assert mh_Q.shape == torch.Size([batch_size, self.n_heads, seq_length, self.head_dim])
        else:
            assert mh_Q.shape == torch.Size([batch_size, self.n_heads, seq_length, self.head_dim])
        assert mh_K.shape == torch.Size([batch_size, self.n_heads, seq_length, self.head_dim])
        assert mh_V.shape == torch.Size([batch_size, self.n_heads, seq_length, self.head_dim])
        #print(f'enabled cache :{self.kv_cache_enabled}')
        
        
        """ Attention Score """
        # Attention scores: [B, H, T, Dh] @ [B, H, Dh, T] -> [B, H, T, T]
        #print(f"Q:{mh_Q.shape},K transpoed:{mh_K.transpose(-2, -1).shape}")
        scores = mh_Q @ mh_K.transpose(-2, -1)
        #print(scores.shape)

        """ Attention Assertions """
        
        """
        assert scores.shape == torch.Size([batch_size, self.n_heads, seq_length, seq_length])
        """
        scores.to("cuda:0") #TO DO remove
        scaled_scores = scores / math.sqrt(self.head_dim)

        # Causal mask: True where key position j is in the future of query position i.
        # Shape: [T, T], broadcastable to [B, H, T, T]

        mask = torch.ones(
        (seq_length, seq_length),
        device=scaled_scores.device,
        dtype=torch.bool,
        )

        mask = torch.triu(mask, diagonal=1)
        # Replace future-token logits with -inf.
        masked_scores = scaled_scores.masked_fill(mask, float("-inf"))
        # Softmax over key-token dimension.
        softmax_scores = m(masked_scores)
        assert softmax_scores.shape == torch.Size([batch_size, self.n_heads, seq_length, seq_length])
        # Attention output: [B, H, T, T] @ [B, H, T, Dh] -> [B, H, T, Dh]
        attention_matrix = softmax_scores @ mh_V
        assert attention_matrix.shape == torch.Size([batch_size, self.n_heads, seq_length, self.head_dim])
        # Merge heads:
        # [B, H, T, Dh] -> [B, T, H, Dh] -> [B, T, D]
        attention_matrix = torch.movedim(attention_matrix, (1, 2), (2, 1))
        attention_matrix = attention_matrix.reshape(batch_size, seq_length, self.d_model)
        assert attention_matrix.shape == torch.Size([batch_size, seq_length, self.d_model])

        return self.final_projection(attention_matrix)
        
        
    def forward(self,embeddings:torch.tensor):
        #print(f"Embedding shape : {embeddings.shape}")
        """ I/ Q, K, V Projection """
        batch_size,seq_length,_=embeddings.shape
        multi_head_proj=self._qkv_projection_helper(embeddings=embeddings,batch_size=batch_size,seq_length=seq_length)
        
        """ II/ Attention Compute """
        causal_attention=self._causal_attention_helper(multi_head_proj,batch_size=batch_size,seq_length=seq_length)
        
        return causal_attention
        
"""
Input : Merged heads of shape => [B, T, d_model]
"""
class FeedForward(nn.Module):
    def __init__(self,d_model,d_expansion,new_gelu):
        super().__init__()
        self.d_expansion=d_expansion
        self.up_proj=nn.Linear(in_features=d_model,out_features=self.d_expansion)

        
        """Activation"""
        self.activation=new_gelu
        
        """Setting parameters """
        self.down_proj=nn.Linear(in_features=d_expansion,out_features=d_model)
    
    def forward(self,x):
        mlp_input=x
        x=self.up_proj(x) #[1, 7, 3072]
        """ Expansion Shape Assertion """
        assert x.shape[-1] == self.d_expansion  
        x=self.activation(x)
        x=self.down_proj(x)
        """ Output Shape Assertion """
        assert x.shape == mlp_input.shape #checking invariance.
        
        """ Output 
        MLP forward shape => [batch_size,seq_length,d_model]
        new residual (unaffected by linear layer) shape => [batch_size,seq_length,d_model] 
        """
        return x

""" 
INPUT : Embeddings
Output : Embedding matrix of shape => [batch_size,seq_length,d_model] 

"""

    

class TinyDecoderBlock(nn.Module):

    def __init__(self,config,kv_cache_enabled,layer_idx=0):
        super().__init__()
        self.config=config
        self.kv_cache_enabled=kv_cache_enabled
        self.layer_id=layer_idx        
        self.d_model=self.config.d_model
        self.n_heads=self.config.n_heads
        self.head_dim=self.config.d_model//self.n_heads
        self.d_expansion=self.config.d_expansion
        
        self.layer_norm_1=nn.LayerNorm(normalized_shape=self.d_model,eps=self.config.layer_norm_epsilon)
    
        
        self.layer_norm_2=nn.LayerNorm(normalized_shape=self.d_model,eps=self.config.layer_norm_epsilon)
        
        
        self.attention_module=CausalSelfAttention(d_model=self.d_model,
                                        n_heads=self.n_heads,
                                        head_dim=self.head_dim,
                                        kv_cache_enabled=self.kv_cache_enabled,
                                        )
            
        self.mlp=FeedForward(d_model=self.d_model,
                            d_expansion=self.d_expansion,
                            new_gelu=config.activation,
                            )        
        
    def forward(self,embeddings):
        """Computing Attention | Contract : [B,T,d_model] => Instance => [B,T,d_model] """
        #print(f"layer{self.layer_id}")
        pre_attention_residual=embeddings
        embeddings=self.layer_norm_1(embeddings)
        attention=self.attention_module(embeddings=embeddings)
        pre_mlp_residual=attention+pre_attention_residual
        ln2_output=self.layer_norm_2(pre_mlp_residual)
        post_mlp=self.mlp(ln2_output)
        output=pre_mlp_residual+post_mlp
        return output


class TinyModel(nn.Module):
    def __init__(self, config,kv_cache_enabled):
        super().__init__()
        self.kv_cache_enabled=kv_cache_enabled
        self.config = config

        # Embeddings
        self.wte = nn.Embedding(
            config.vocab_size,
            config.d_model,
        )

        self.wpe = nn.Embedding(
            config.context_length,
            config.d_model,
        )

        # Transformer stack
        self.h = nn.ModuleList([
            TinyDecoderBlock(
                config=config,
                layer_idx=i,
                kv_cache_enabled=self.kv_cache_enabled,
            )
            for i in range(config.num_layers)
        ])

        # Final LayerNorm
        self.final_ln = nn.LayerNorm(
            normalized_shape=config.d_model,
            eps=config.layer_norm_epsilon,
        )

        # GPT-2 ties the LM head to the token embedding matrix.
        self.lm_head = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        self.lm_head.weight = self.wte.weight
        


        
    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape

        position_ids = torch.arange(
            seq_length,
            device=input_ids.device,
        )

        token_embeddings = self.wte(input_ids)
        position_embeddings = self.wpe(position_ids)

        hidden_states = token_embeddings + position_embeddings

        for layer in self.h:
            hidden_states=layer(hidden_states)
        
        hidden_states = self.final_ln(hidden_states)

        logits = self.lm_head(hidden_states) #shape => [B,T,vocab_size]

        return logits


 

    


    



    
